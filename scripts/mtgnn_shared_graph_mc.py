"""Reproducible ``round1 shared-graph MC v1`` evaluation for Shanghai MTGNN.

Each checkpoint and fixed-sequence draw seed generates one full learned adjacency.
That checkpoint-local graph is injected into every test batch for the draw. The
primary contrast is the equal-weight mean of per-draw metrics; metrics of the
MC-mean predictions are retained only as a secondary ensemble diagnostic. The
initial D=32 run is preserved and transparently continued to D=512 solely because
its observed MC-SE exceeded the numerical-precision threshold.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.backbone import build_backbone
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.features import build_context_features
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.mtgnn_backbone import (
    MTGNNBackbone,
    generate_mtgnn_shared_graph,
    use_mtgnn_shared_graph,
)
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.train_mars_flow import apply_checkpoint_context_keep

PROTOCOL_NAME = "round1 shared-graph MC v1"
INITIAL_DRAW_COUNT = 32
DRAW_COUNT = 512
BASE_DRAW_SEED = 20261113
TRAINING_SEEDS = (1, 2, 3)
VARIANTS = ("raw", "clipped", "mars")
SE_TARGET = 0.001
REPEAT_TOLERANCE = 1e-6
BATCH_SCORE_TOLERANCE = 0.001


def make_draw_seeds(
    draws: int = DRAW_COUNT,
    base_draw_seed: int = BASE_DRAW_SEED,
) -> list[int]:
    """Base + index; only the initial 32 and authorized 512-draw sets are valid."""
    if draws not in (INITIAL_DRAW_COUNT, DRAW_COUNT):
        raise ValueError("round1 shared-graph MC v1 allows only D=32 or D=512")
    if base_draw_seed != BASE_DRAW_SEED:
        raise ValueError("round1 shared-graph MC v1 fixes base=20261113")
    return [int(base_draw_seed) + index for index in range(int(draws))]


def scalar_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    """Equal-weight mean, sample SD (ddof=1), and SE of that mean."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("summary values must be a non-empty finite vector")
    mean = float(array.mean(dtype=np.float64))
    sample_sd = float(array.std(ddof=1)) if len(array) > 1 else None
    se = sample_sd / math.sqrt(len(array)) if sample_sd is not None else None
    return {
        "n": int(len(array)),
        "mean": mean,
        "sample_sd": sample_sd,
        "se": None if se is None else float(se),
    }


def _metric_level(channel_mae: np.ndarray) -> dict[str, float]:
    channel_mae = np.asarray(channel_mae, dtype=np.float64)
    if channel_mae.ndim != 1 or len(channel_mae) < 2:
        raise ValueError("station flow metrics require entry and exit channels")
    entry = float(channel_mae[0])
    exit_ = float(channel_mae[1])
    return {
        "mae": float(channel_mae.mean(dtype=np.float64)),
        "entry_mae": entry,
        "exit_mae": exit_,
        "station_score": float(0.5 * (entry + exit_)),
    }


def metrics_from_absolute_sums(
    absolute_sums: np.ndarray,
    *,
    window_count: int,
    station_count: int,
) -> dict[str, object]:
    """Convert [H,F] sums over windows and stations to overall/per-H metrics."""
    sums = np.asarray(absolute_sums, dtype=np.float64)
    if sums.ndim != 2 or window_count < 1 or station_count < 1:
        raise ValueError("invalid absolute-sum shape or aggregation dimensions")
    denominator = float(window_count * station_count)
    horizons = {
        str(horizon + 1): _metric_level(sums[horizon] / denominator)
        for horizon in range(sums.shape[0])
    }
    return {
        "overall": _metric_level(sums.sum(axis=0) / (denominator * sums.shape[0])),
        "horizons": horizons,
    }


def metrics_from_arrays(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, object]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("prediction and target must have identical [W,H,N,F] shapes")
    absolute_sums = np.abs(prediction - target).sum(axis=(0, 2), dtype=np.float64)
    return metrics_from_absolute_sums(
        absolute_sums,
        window_count=prediction.shape[0],
        station_count=prediction.shape[2],
    )


def clip_backbone_and_apply_correction(
    raw: np.ndarray,
    correction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return clipped=max(B,0), MARS=max(B+C,0), using direct pre-clip C."""
    raw = np.asarray(raw, dtype=np.float64)
    correction = np.asarray(correction, dtype=np.float64)
    if raw.shape != correction.shape:
        raise ValueError("raw and correction shapes differ")
    return np.maximum(raw, 0.0), np.maximum(raw + correction, 0.0)


def paired_difference(
    left: dict[str, object],
    right: dict[str, object],
) -> dict[str, object]:
    if set(left) != set(right):
        raise ValueError("paired metric structures differ")
    result: dict[str, object] = {}
    for key in left:
        if isinstance(left[key], dict):
            result[key] = paired_difference(left[key], right[key])  # type: ignore[arg-type]
        else:
            result[key] = float(left[key]) - float(right[key])
    return result


def metric_summary(records: Sequence[dict[str, object]]) -> dict[str, object]:
    """Summarize corresponding per-unit metrics without pooling across units."""
    if not records:
        raise ValueError("metric_summary requires at least one record")

    def summarize(path: tuple[str, ...]) -> dict[str, object]:
        values: list[object] = []
        for record in records:
            value: object = record
            for key in path:
                value = value[key]  # type: ignore[index]
            values.append(value)
        first = values[0]
        if isinstance(first, dict):
            return {
                key: summarize((*path, key))
                for key in first
            }
        return scalar_summary(float(value) for value in values)

    return summarize(())


def metric_summary_means(summary: dict[str, object]) -> dict[str, object]:
    """Strip a metric summary to means for equal-weight training-seed summary."""
    if set(summary) == {"n", "mean", "sample_sd", "se"}:
        return float(summary["mean"])
    return {key: metric_summary_means(value) for key, value in summary.items()}


def _station_score_leaves(metrics: dict[str, object], path: tuple[str, ...] = ()):
    for key, value in metrics.items():
        if key == "station_score":
            yield (*path, key), value
        elif isinstance(value, dict):
            yield from _station_score_leaves(value, (*path, key))


def max_station_score_se(summary: dict[str, object]) -> float:
    values = [float(value["se"]) for _, value in _station_score_leaves(summary)]
    if not values:
        raise ValueError("no station-score SE found")
    return max(values)


def max_station_score_delta(
    left: dict[str, object],
    right: dict[str, object],
) -> float:
    left_values = dict(_station_score_leaves(left))
    right_values = dict(_station_score_leaves(right))
    if left_values.keys() != right_values.keys():
        raise ValueError("station-score structures differ")
    return max(
        abs(float(left_values[path]) - float(right_values[path]))
        for path in left_values
    )


def decomposition_max_abs(paired: dict[str, object]) -> float:
    errors: list[float] = []

    def visit(path: tuple[str, ...]) -> None:
        raw_mars: object = paired["raw_minus_mars"]
        raw_clipped: object = paired["raw_minus_clipped"]
        clipped_mars: object = paired["clipped_minus_mars"]
        for key in path:
            raw_mars = raw_mars[key]  # type: ignore[index]
            raw_clipped = raw_clipped[key]  # type: ignore[index]
            clipped_mars = clipped_mars[key]  # type: ignore[index]
        if isinstance(raw_mars, dict):
            for key in raw_mars:
                visit((*path, key))
        else:
            errors.append(
                abs(float(raw_mars) - float(raw_clipped) - float(clipped_mars))
            )

    visit(())
    return max(errors)


class DrawStatistics:
    """Float64 whole-window accumulator; no unweighted batch-mean averaging."""

    def __init__(
        self,
        window_count: int,
        horizon_steps: int,
        station_count: int,
        feature_count: int,
    ) -> None:
        self.shape = (window_count, horizon_steps, station_count, feature_count)
        self.absolute_sums = np.zeros((3, horizon_steps, feature_count), dtype=np.float64)
        self.window_mae = np.zeros(
            (3, window_count, horizon_steps, feature_count), dtype=np.float64
        )
        self.visits = np.zeros(window_count, dtype=np.int64)

    def update(
        self,
        origins: np.ndarray,
        predictions: Sequence[np.ndarray],
        target: np.ndarray,
    ) -> None:
        origins = np.asarray(origins, dtype=np.int64)
        target = np.asarray(target, dtype=np.float64)
        if len(predictions) != 3 or origins.ndim != 1:
            raise ValueError("expected raw/clipped/MARS and one-dimensional origins")
        if len(set(origins.tolist())) != len(origins):
            raise ValueError("duplicate origins within a batch")
        if np.any(origins < 0) or np.any(origins >= self.shape[0]):
            raise ValueError("origin outside test window range")
        if np.any(self.visits[origins] != 0):
            raise ValueError("test origin visited twice within one draw")
        expected_batch_shape = (len(origins), *self.shape[1:])
        if target.shape != expected_batch_shape:
            raise ValueError("target batch shape mismatch")
        for variant_index, prediction in enumerate(predictions):
            prediction = np.asarray(prediction, dtype=np.float64)
            if prediction.shape != expected_batch_shape:
                raise ValueError("prediction batch shape mismatch")
            absolute = np.abs(prediction - target)
            self.absolute_sums[variant_index] += absolute.sum(
                axis=(0, 2), dtype=np.float64
            )
            self.window_mae[variant_index, origins] = absolute.mean(
                axis=2, dtype=np.float64
            )
        self.visits[origins] += 1

    def finalize(self) -> tuple[dict[str, dict[str, object]], np.ndarray]:
        if not np.all(self.visits == 1):
            raise AssertionError("every test origin must be visited exactly once per draw")
        metrics = {
            variant: metrics_from_absolute_sums(
                self.absolute_sums[index],
                window_count=self.shape[0],
                station_count=self.shape[2],
            )
            for index, variant in enumerate(VARIANTS)
        }
        return metrics, self.window_mae.copy()


class EnsembleStatistics:
    """Online float64 per-array sums over draws, including direct correction C."""

    @classmethod
    def from_means(
        cls,
        means: dict[str, np.ndarray],
        draws: int,
    ) -> EnsembleStatistics:
        """Resume online sums from an immutable float64 snapshot mean."""
        if draws < 1 or set(means) != {*VARIANTS, "correction"}:
            raise ValueError("snapshot means must contain raw/clipped/mars/correction")
        arrays = {name: np.asarray(value, dtype=np.float64) for name, value in means.items()}
        shape = arrays["raw"].shape
        if len(shape) != 4 or any(value.shape != shape for value in arrays.values()):
            raise ValueError("snapshot mean shapes differ or are not [W,H,N,F]")
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("snapshot means must be finite")
        restored = cls(shape)
        for name, value in arrays.items():
            restored.sums[name][...] = value * draws
        restored.visits[:] = draws
        return restored

    def __init__(self, shape: tuple[int, int, int, int]) -> None:
        self.shape = shape
        self.sums = {
            name: np.zeros(shape, dtype=np.float64)
            for name in (*VARIANTS, "correction")
        }
        self.visits = np.zeros(shape[0], dtype=np.int64)

    def update(
        self,
        origins: np.ndarray,
        raw: np.ndarray,
        clipped: np.ndarray,
        mars: np.ndarray,
        correction: np.ndarray,
    ) -> None:
        for name, value in zip(
            (*VARIANTS, "correction"), (raw, clipped, mars, correction)
        ):
            value64 = np.asarray(value, dtype=np.float64)
            if value64.shape != (len(origins), *self.shape[1:]):
                raise ValueError(f"{name} ensemble batch shape mismatch")
            self.sums[name][origins] += value64
        self.visits[origins] += 1

    def finalize(self, draws: int) -> dict[str, np.ndarray]:
        if not np.all(self.visits == draws):
            raise AssertionError("ensemble visits do not equal D for every origin")
        return {name: value / draws for name, value in self.sums.items()}


@dataclass
class DrawResult:
    record: dict[str, object]
    window_mae: np.ndarray
    correction_reference: np.ndarray
    predictions: dict[str, np.ndarray] | None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _loader_targets(loader, test_start: int) -> tuple[np.ndarray, np.ndarray]:
    window_count = len(loader.dataset)
    targets: np.ndarray | None = None
    origins = np.full(window_count, -1, dtype=np.int64)
    for batch in loader:
        target, index = batch[1], batch[-1]
        index_numpy = index.numpy().astype(np.int64)
        local = index_numpy - test_start
        if targets is None:
            targets = np.empty((window_count, *target.shape[1:]), dtype=np.float32)
        if np.any(local < 0) or np.any(local >= window_count):
            raise AssertionError("test loader origin outside split")
        targets[local] = target.numpy()
        origins[local] = index_numpy
    expected = np.arange(test_start, test_start + window_count, dtype=np.int64)
    if targets is None or not np.array_equal(origins, expected):
        raise AssertionError("test targets/origins are incomplete or misaligned")
    return targets, origins


def _predictions_for_comparison(
    result: DrawResult,
) -> dict[str, np.ndarray]:
    if result.predictions is None:
        raise AssertionError("retained predictions required for this verification")
    return result.predictions


def run_draw(
    model: MARSFlow,
    loader,
    *,
    device: torch.device,
    graph,
    target: np.ndarray,
    origins: np.ndarray,
    test_start: int,
    ensemble: EnsembleStatistics | None,
    correction_reference: np.ndarray | None,
    retain_predictions: bool,
) -> DrawResult:
    backbone = model.backbone
    if not isinstance(backbone, MTGNNBackbone):
        raise TypeError("shared-graph MC requires an MTGNN backbone")
    statistics = DrawStatistics(*target.shape)
    retained = (
        {
            name: np.empty(target.shape, dtype=np.float32)
            for name in (*VARIANTS, "correction")
        }
        if retain_predictions
        else None
    )
    capture_correction = correction_reference is None
    if capture_correction:
        correction_reference = np.empty(target.shape, dtype=np.float32)
    clip_identity_max_abs = 0.0
    correction_cross_draw_max_abs = 0.0
    original_own_forward = backbone.core.gc.__dict__.get("forward")
    had_own_forward = "forward" in backbone.core.gc.__dict__

    with use_mtgnn_shared_graph(backbone, graph) as cache_audit:
        with torch.no_grad():
            for history, target_batch, context_batch, index in loader:
                origin_batch = index.numpy().astype(np.int64)
                local = origin_batch - test_start
                if not np.array_equal(origin_batch, origins[local]):
                    raise AssertionError("batch origins do not align with the test split")
                if not np.array_equal(target_batch.numpy(), target[local]):
                    raise AssertionError("batch targets changed across draws")
                output = model(
                    history.to(device),
                    context_batch.to(device),
                    origins=index.to(device),
                )
                raw = output["backbone_prediction"]
                correction = output["correction"]
                mars = output["prediction"]
                clipped = raw.clamp_min(0.0)
                expected_mars = (raw + correction).clamp_min(0.0)
                batch_clip_error = float((mars - expected_mars).abs().max().cpu())
                clip_identity_max_abs = max(clip_identity_max_abs, batch_clip_error)
                if batch_clip_error > REPEAT_TOLERANCE:
                    raise AssertionError("P_d != max(B_d+C,0)")

                arrays = {
                    "raw": raw.cpu().numpy(),
                    "clipped": clipped.cpu().numpy(),
                    "mars": mars.cpu().numpy(),
                    "correction": correction.cpu().numpy(),
                }
                if capture_correction:
                    correction_reference[local] = arrays["correction"]
                else:
                    difference = float(
                        np.max(
                            np.abs(
                                correction_reference[local] - arrays["correction"]
                            )
                        )
                    )
                    correction_cross_draw_max_abs = max(
                        correction_cross_draw_max_abs, difference
                    )
                    if difference != 0.0:
                        raise AssertionError(
                            "direct pre-clip correction changed across draws; "
                            f"max_abs={difference}; evaluation stopped"
                        )
                statistics.update(
                    local,
                    (arrays["raw"], arrays["clipped"], arrays["mars"]),
                    target_batch.numpy(),
                )
                if ensemble is not None:
                    ensemble.update(
                        local,
                        arrays["raw"],
                        arrays["clipped"],
                        arrays["mars"],
                        arrays["correction"],
                    )
                if retained is not None:
                    for name in retained:
                        retained[name][local] = arrays[name]

    cache_restored = (
        ("forward" in backbone.core.gc.__dict__) == had_own_forward
        and (
            not had_own_forward
            or backbone.core.gc.__dict__["forward"] is original_own_forward
        )
    )
    batch_hashes = list(cache_audit["batch_graph_sha256"])
    object_ids = list(cache_audit["returned_object_ids"])
    cache_passed = (
        cache_restored
        and cache_audit["forward_calls"] == len(loader)
        and len(batch_hashes) == len(loader)
        and all(value == graph.sha256 for value in batch_hashes)
        and len(set(object_ids)) == 1
    )
    if not cache_passed:
        raise AssertionError("cached graph was not used identically by every batch")
    metrics, window_mae = statistics.finalize()
    paired = {
        "raw_minus_mars": paired_difference(metrics["raw"], metrics["mars"]),
        "clipped_minus_mars": paired_difference(
            metrics["clipped"], metrics["mars"]
        ),
        "raw_minus_clipped": paired_difference(metrics["raw"], metrics["clipped"]),
    }
    decomposition_error = decomposition_max_abs(paired)
    if decomposition_error > 1e-10:
        raise AssertionError("raw->clipped->MARS metric decomposition failed")
    record: dict[str, object] = {
        "draw_index": int(graph.draw_seed - BASE_DRAW_SEED),
        "draw_seed": int(graph.draw_seed),
        "graph_sha256": graph.sha256,
        "graph_cache": {
            "batch_count": len(loader),
            "forward_calls": cache_audit["forward_calls"],
            "batch_graph_sha256": batch_hashes,
            "single_adjacency_object": len(set(object_ids)) == 1,
            "original_forward_restored": cache_restored,
            "all_passed": cache_passed,
        },
        "metrics": metrics,
        "paired": paired,
        "verification": {
            "target_origins_shape_passed": True,
            "clip_identity_max_abs": clip_identity_max_abs,
            "correction_cross_draw_max_abs": correction_cross_draw_max_abs,
            "decomposition_max_abs": decomposition_error,
            "all_origins_visited_once": True,
        },
    }
    return DrawResult(record, window_mae, correction_reference, retained)


def _legacy_descriptive(
    repository_root: Path,
    checkpoint: dict,
    seed: int,
    mean_of_draws: dict[str, object],
) -> dict[str, object]:
    summary = checkpoint["summary"]["test_metrics"]
    dump_path = repository_root / "outputs/preds" / f"mtgnn_shanghai_seed{seed}.npz"
    with np.load(dump_path, allow_pickle=False) as dump:
        raw = np.asarray(dump["backbone"], dtype=np.float32)
        clipped, expected_mars = clip_backbone_and_apply_correction(
            raw, dump["correction"]
        )
        mars = np.asarray(dump["prediction"], dtype=np.float32)
        if not np.array_equal(mars, expected_mars.astype(np.float32)):
            raise AssertionError("historical dump clip identity does not hold")
        target = dump["target"]
        dump_metrics = {
            "raw": metrics_from_arrays(raw, target),
            "clipped": metrics_from_arrays(clipped, target),
            "mars": metrics_from_arrays(mars, target),
        }
    mc_raw = mean_of_draws["raw"]["overall"]["station_score"]["mean"]
    mc_mars = mean_of_draws["mars"]["overall"]["station_score"]["mean"]
    return {
        "layer": "legacy descriptive observations, separate from shared-graph MC",
        "comparison_policy": (
            "descriptive differences only; no OK/MISMATCH parity label and no 1e-3 gate"
        ),
        "checkpoint_reference": {
            "source": "checkpoint.summary.test_metrics (single post-training draw; RNG not saved)",
            "raw_station_score": float(summary["backbone_station_score"]),
            "mars_station_score": float(summary["station_score"]),
        },
        "historical_dump": {
            "source": str(dump_path.relative_to(repository_root)),
            "snapshot": "a different legacy per-batch random-graph evaluation",
            "metrics": dump_metrics,
        },
        "difference_from_primary_mc_mean": {
            "checkpoint_reference_raw_minus_mc": float(
                summary["backbone_station_score"] - mc_raw
            ),
            "checkpoint_reference_mars_minus_mc": float(summary["station_score"] - mc_mars),
            "historical_dump_raw_minus_mc": float(
                dump_metrics["raw"]["overall"]["station_score"] - mc_raw
            ),
            "historical_dump_mars_minus_mc": float(
                dump_metrics["mars"]["overall"]["station_score"] - mc_mars
            ),
        },
    }


def _source_diff(repository_root: Path) -> dict[str, object]:
    tracked = subprocess.check_output(
        ["git", "diff", "--binary", "--", "."], cwd=repository_root
    )
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "*.py"],
        cwd=repository_root,
        text=True,
    ).splitlines()
    untracked_records = []
    digest = hashlib.sha256(tracked)
    for relative in sorted(untracked):
        path = repository_root / relative
        source = path.read_bytes()
        digest.update(relative.encode() + b"\0" + source + b"\0")
        untracked_records.append({"path": relative, "sha256": hashlib.sha256(source).hexdigest()})
    return {
        "scope": "tracked git diff plus every untracked Python source hash under code/MARS-Flow",
        "combined_sha256": digest.hexdigest(),
        "tracked_diff": tracked.decode(errors="replace"),
        "untracked_python": untracked_records,
    }


def _file_record(repository_root: Path, path: Path, *, hash_file: bool = True) -> dict[str, object]:
    record: dict[str, object] = {
        "path": str(path.relative_to(repository_root)),
        "size_bytes": path.stat().st_size,
    }
    if hash_file:
        record["sha256"] = _sha256(path)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config", type=Path, default=Path("configs/mtgnn_shanghai.yaml"))
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    started_at = _utc_now()
    started = time.perf_counter()
    repository_root = Path(__file__).resolve().parents[1]
    config_path = resolve_path(repository_root, args.config)
    config = load_config(config_path)
    device = select_device(args.device)
    data = load_prepared_data(
        resolve_path(repository_root, config["data"]["prepared_path"])
    )
    draw_seeds = make_draw_seeds()
    batch_size = int(config["data"]["batch_size"])
    if batch_size != 64:
        raise ValueError("historical primary MTGNN evaluation batch size must be 64")
    nvidia_smi = subprocess.run(
        ["nvidia-smi"], text=True, capture_output=True, check=False
    ).stdout
    status_before = subprocess.check_output(
        ["git", "status", "--short"], cwd=repository_root, text=True
    )
    output_json = repository_root / "outputs/round1/json/mtgnn_shared_graph_mc.json"
    manifest_json = repository_root / "outputs/round1/json/mtgnn_mc_manifest.json"
    prediction_dir = repository_root / "outputs/round1/preds/mtgnn_mc"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    initial_report_path = repository_root / "outputs/round1/json/mtgnn_shared_graph_mc_d32.json"
    initial_prediction_dir = repository_root / "outputs/round1/preds/mtgnn_mc_d32"
    initial_report = json.loads(initial_report_path.read_text(encoding="utf-8"))
    if (
        initial_report["protocol"]["draws"] != INITIAL_DRAW_COUNT
        or initial_report["protocol"]["draw_seeds"]
        != make_draw_seeds(INITIAL_DRAW_COUNT)
        or len(initial_report["runs"]) != len(TRAINING_SEEDS)
        or any(
            len(run["draws"]) != INITIAL_DRAW_COUNT
            for run in initial_report["runs"]
        )
    ):
        raise AssertionError("immutable D=32 snapshot is incomplete or has different seeds")
    expansion_trigger = {
        "reason": "observed MC-SE above threshold",
        "observed_draws": INITIAL_DRAW_COUNT,
        "source": str(initial_report_path.relative_to(repository_root)),
        "source_sha256": _sha256(initial_report_path),
        "max_overall_station_score_se": max(
            float(
                run["primary_mean_of_draw_metrics"][variant]["overall"][
                    "station_score"
                ]["se"]
            )
            for run in initial_report["runs"]
            for variant in VARIANTS
        ),
        "max_overall_and_horizon_station_score_se": float(
            initial_report["verification"]["max_station_score_se"]
        ),
        "per_seed_overall_station_score_se": {
            str(run["seed"]): {
                variant: float(
                    run["primary_mean_of_draw_metrics"][variant]["overall"][
                        "station_score"
                    ]["se"]
                )
                for variant in VARIANTS
            }
            for run in initial_report["runs"]
        },
        "rule": (
            "retain draws 0-31 and append draws 32-511 using the unchanged "
            "base+index sequence for every checkpoint; do not replace or select draws"
        ),
        "authorization": "transparent one-time MC-SE-driven expansion; not preregistered",
    }
    initial_snapshot_paths = [
        initial_report_path,
        repository_root / "outputs/round1/json/mtgnn_mc_manifest_d32.json",
        repository_root / "outputs/round1/logs/mtgnn_shared_graph_mc_d32.log",
        repository_root / "outputs/round1/logs/mtgnn_mc_d32_snapshot.sha256",
        *[
            initial_prediction_dir / f"mtgnn_shanghai_seed{seed}.npz"
            for seed in TRAINING_SEEDS
        ],
    ]

    runs: list[dict[str, object]] = []
    repeat_records: list[dict[str, object]] = []
    batch_records: list[dict[str, object]] = []
    npz_records: list[dict[str, object]] = []
    graph_manifest: dict[str, object] = {}
    initial_integrity_records: list[dict[str, object]] = []
    expanded_graph_checks: list[dict[str, object]] = []

    for seed in TRAINING_SEEDS:
        run_started = time.perf_counter()
        checkpoint_path = repository_root / "checkpoints" / f"mars_flow_mtgnn_shanghai_seed{seed}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        backbone = build_backbone(
            checkpoint["backbone_config"], checkpoint["backbone_state"], device
        )
        if not isinstance(backbone, MTGNNBackbone):
            raise TypeError(f"checkpoint seed {seed} did not build MTGNN")
        station_features = checkpoint["station_features"].cpu().numpy().astype(np.float32)
        reliability = {
            name: values.cpu().numpy().astype(np.float32)
            for name, values in checkpoint["reliability"].items()
        }
        model_config = MARSFlowConfig(**checkpoint["model_config"])
        context = build_context_features(
            values=data.values,
            time_keys=data.time_keys,
            station_features=station_features,
            history_steps=model_config.history_steps,
            horizon_steps=model_config.horizon_steps,
            reliability=reliability,
        )
        context = apply_checkpoint_context_keep(context, checkpoint)
        loaders = {}
        split_slices = None
        for size in (64, 32):
            _, _, loader, current_slices = make_loaders(
                data.values,
                history_steps=model_config.history_steps,
                horizon_steps=model_config.horizon_steps,
                batch_size=size,
                train_ratio=float(config["data"]["train_ratio"]),
                validation_ratio=float(config["data"]["validation_ratio"]),
                num_workers=int(config["data"].get("num_workers", 0)),
                context_features=context,
                return_index=True,
            )
            loaders[size] = loader
            if split_slices is None:
                split_slices = current_slices
            elif split_slices != current_slices:
                raise AssertionError("batch-size loaders use different test splits")
        test_start = int(split_slices[2].start or 0)
        target, origins = _loader_targets(loaders[64], test_start)
        target32, origins32 = _loader_targets(loaders[32], test_start)
        if not np.array_equal(origins, origins32) or not np.array_equal(target, target32):
            raise AssertionError("batch32/64 target or origin alignment failed")
        model = MARSFlow(model_config, backbone=backbone, station_features=station_features).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        backbone.eval()

        initial_run = next(
            run for run in initial_report["runs"] if run["seed"] == seed
        )
        initial_npz_path = initial_prediction_dir / f"mtgnn_shanghai_seed{seed}.npz"
        with np.load(initial_npz_path, allow_pickle=False) as initial_npz:
            initial_window_shape = (INITIAL_DRAW_COUNT, *target.shape[:2], target.shape[-1])
            initial_arrays_integrity = (
                np.array_equal(initial_npz["origins"], origins)
                and np.array_equal(initial_npz["target"], target)
                and np.array_equal(
                    initial_npz["draw_seeds"], make_draw_seeds(INITIAL_DRAW_COUNT)
                )
                and initial_npz["graph_sha256"].tolist()
                == [draw["graph_sha256"] for draw in initial_run["draws"]]
                and all(
                    initial_npz[name].shape == target.shape
                    for name in ("prediction", "backbone", "clipped_backbone", "correction")
                )
                and all(
                    initial_npz[name].shape == initial_window_shape
                    for name in ("raw_window_mae", "clipped_window_mae", "mars_window_mae")
                )
            )
            if not initial_arrays_integrity:
                raise AssertionError(f"D=32 NPZ integrity failed for seed {seed}")
            initial_means = {
                "raw": np.asarray(initial_npz["backbone"], dtype=np.float64),
                "clipped": np.asarray(initial_npz["clipped_backbone"], dtype=np.float64),
                "mars": np.asarray(initial_npz["prediction"], dtype=np.float64),
                "correction": np.asarray(initial_npz["correction"], dtype=np.float64),
            }
            initial_window_losses = np.stack(
                [
                    np.asarray(initial_npz["raw_window_mae"], dtype=np.float64),
                    np.asarray(initial_npz["clipped_window_mae"], dtype=np.float64),
                    np.asarray(initial_npz["mars_window_mae"], dtype=np.float64),
                ]
            )
        ensemble = EnsembleStatistics.from_means(initial_means, INITIAL_DRAW_COUNT)
        correction_reference: np.ndarray | None = None
        draws: list[dict[str, object]] = list(initial_run["draws"])
        window_losses = np.empty(
            (3, DRAW_COUNT, *target.shape[:2], target.shape[-1]), dtype=np.float64
        )
        window_losses[:, :INITIAL_DRAW_COUNT] = initial_window_losses
        graph_manifest[str(seed)] = {
            str(draw["draw_seed"]): draw["graph_sha256"] for draw in draws
        }
        initial_graph_hashes_match = True
        initial_draw0_metrics_match = False
        initial_draw0_window_match = False
        for draw_index, draw_seed in enumerate(draw_seeds):
            graph = generate_mtgnn_shared_graph(backbone, draw_seed)
            if draw_index < INITIAL_DRAW_COUNT:
                initial_graph_hashes_match &= (
                    graph.sha256 == draws[draw_index]["graph_sha256"]
                )
                if draw_index != 0:
                    continue
                result = run_draw(
                    model,
                    loaders[64],
                    device=device,
                    graph=graph,
                    target=target,
                    origins=origins,
                    test_start=test_start,
                    ensemble=None,
                    correction_reference=None,
                    retain_predictions=True,
                )
                initial_draw0_metrics_match = (
                    result.record["metrics"] == draws[0]["metrics"]
                    and result.record["paired"] == draws[0]["paired"]
                )
                initial_draw0_window_match = bool(
                    np.array_equal(result.window_mae, window_losses[:, 0])
                )
                if not initial_draw0_metrics_match or not initial_draw0_window_match:
                    raise AssertionError("D=32 draw-0 replay differs from its snapshot")
            else:
                graph_manifest[str(seed)][str(draw_seed)] = graph.sha256
                result = run_draw(
                    model,
                    loaders[64],
                    device=device,
                    graph=graph,
                    target=target,
                    origins=origins,
                    test_start=test_start,
                    ensemble=ensemble,
                    correction_reference=correction_reference,
                    retain_predictions=False,
                )
                draws.append(result.record)
                window_losses[:, draw_index] = result.window_mae
                if draw_index in (INITIAL_DRAW_COUNT, DRAW_COUNT - 1):
                    repeated_graph = generate_mtgnn_shared_graph(backbone, draw_seed)
                    expanded_graph_checks.append(
                        {
                            "seed": seed,
                            "draw_index": draw_index,
                            "draw_seed": draw_seed,
                            "graph_sha256": graph.sha256,
                            "independent_hash_match": (
                                graph.sha256 == repeated_graph.sha256
                            ),
                            "window_loss_shape": list(result.window_mae.shape),
                            "window_loss_finite": bool(np.isfinite(result.window_mae).all()),
                        }
                    )
            correction_reference = result.correction_reference

            if draw_index == 0:
                batch_result = run_draw(
                    model,
                    loaders[32],
                    device=device,
                    graph=graph,
                    target=target32,
                    origins=origins32,
                    test_start=test_start,
                    ensemble=None,
                    correction_reference=None,
                    retain_predictions=True,
                )
                main_arrays = _predictions_for_comparison(result)
                batch_arrays = _predictions_for_comparison(batch_result)
                window_max_abs = {
                    name: float(np.max(np.abs(main_arrays[name] - batch_arrays[name])))
                    for name in (*VARIANTS, "correction")
                }
                score_delta = max(
                    max_station_score_delta(
                        result.record["metrics"][variant],
                        batch_result.record["metrics"][variant],
                    )
                    for variant in VARIANTS
                )
                batch_records.append(
                    {
                        "seed": seed,
                        "draw_index": draw_index,
                        "draw_seed": draw_seed,
                        "graph_sha256_shared": graph.sha256 == batch_result.record["graph_sha256"],
                        "origins_match": bool(np.array_equal(origins, origins32)),
                        "max_station_score_delta": float(score_delta),
                        "per_window_prediction_max_abs": window_max_abs,
                        "batch64_last_batch_size": len(origins) % 64,
                        "batch32_last_batch_size": len(origins) % 32,
                    }
                )
                if seed == 1:
                    repeat_graph = generate_mtgnn_shared_graph(backbone, draw_seed)
                    repeat_result = run_draw(
                        model,
                        loaders[64],
                        device=device,
                        graph=repeat_graph,
                        target=target,
                        origins=origins,
                        test_start=test_start,
                        ensemble=None,
                        correction_reference=correction_reference,
                        retain_predictions=True,
                    )
                    repeat_arrays = _predictions_for_comparison(repeat_result)
                    repeat_max_abs = {
                        name: float(np.max(np.abs(main_arrays[name] - repeat_arrays[name])))
                        for name in (*VARIANTS, "correction")
                    }
                    repeat_records.append(
                        {
                            "seed": seed,
                            "draw_index": draw_index,
                            "draw_seed": draw_seed,
                            "original_graph_sha256": graph.sha256,
                            "repeat_graph_sha256": repeat_graph.sha256,
                            "graph_hash_match": graph.sha256 == repeat_graph.sha256,
                            "prediction_max_abs": repeat_max_abs,
                        }
                    )
            print(
                f"seed={seed} draw={draw_index + 1:02d}/{DRAW_COUNT} "
                f"mars={result.record['metrics']['mars']['overall']['station_score']:.8f}",
                flush=True,
            )

        if not initial_graph_hashes_match:
            raise AssertionError(f"D=32 graph hashes changed for seed {seed}")
        if len(draws) != DRAW_COUNT or ensemble.visits.tolist() != [DRAW_COUNT] * len(origins):
            raise AssertionError("expanded draw records or online array counts are incomplete")
        initial_integrity_records.append(
            {
                "seed": seed,
                "snapshot_npz": str(initial_npz_path.relative_to(repository_root)),
                "snapshot_npz_sha256": _sha256(initial_npz_path),
                "target_origins_shapes_and_window_arrays_match": bool(initial_arrays_integrity),
                "all_32_graph_hashes_match": bool(initial_graph_hashes_match),
                "draw0_metrics_and_paired_differences_match": bool(initial_draw0_metrics_match),
                "draw0_window_loss_match": bool(initial_draw0_window_match),
                "restored_draws": INITIAL_DRAW_COUNT,
                "appended_draws": DRAW_COUNT - INITIAL_DRAW_COUNT,
                "final_draw_count": len(draws),
            }
        )
        means = ensemble.finalize(DRAW_COUNT)
        mean_of_draws = {
            variant: metric_summary([draw["metrics"][variant] for draw in draws])
            for variant in VARIANTS
        }
        mean_of_draws["paired"] = {
            name: metric_summary([draw["paired"][name] for draw in draws])
            for name in ("raw_minus_mars", "clipped_minus_mars", "raw_minus_clipped")
        }
        ensemble_metrics = {
            variant: metrics_from_arrays(means[variant], target)
            for variant in VARIANTS
        }
        ensemble_metrics["paired"] = {
            "raw_minus_mars": paired_difference(
                ensemble_metrics["raw"], ensemble_metrics["mars"]
            ),
            "clipped_minus_mars": paired_difference(
                ensemble_metrics["clipped"], ensemble_metrics["mars"]
            ),
        }
        npz_path = prediction_dir / f"mtgnn_shanghai_seed{seed}.npz"
        np.savez(
            npz_path,
            prediction=means["mars"],
            backbone=means["raw"],
            clipped_backbone=means["clipped"],
            correction=means["correction"],
            target=target,
            origins=origins,
            raw_window_mae=window_losses[0],
            clipped_window_mae=window_losses[1],
            mars_window_mae=window_losses[2],
            draw_seeds=np.asarray(draw_seeds, dtype=np.int64),
            graph_sha256=np.asarray(
                [draw["graph_sha256"] for draw in draws], dtype="U64"
            ),
        )
        expected_npz_shapes = {
            name: target.shape
            for name in ("prediction", "backbone", "clipped_backbone", "correction", "target")
        }
        expected_npz_shapes.update(
            {
                name: (DRAW_COUNT, *target.shape[:2], target.shape[-1])
                for name in ("raw_window_mae", "clipped_window_mae", "mars_window_mae")
            }
        )
        with np.load(npz_path, allow_pickle=False) as saved_npz:
            npz_integrity = (
                all(saved_npz[name].shape == shape for name, shape in expected_npz_shapes.items())
                and np.array_equal(saved_npz["origins"], origins)
                and np.array_equal(saved_npz["draw_seeds"], draw_seeds)
                and saved_npz["graph_sha256"].tolist()
                == [draw["graph_sha256"] for draw in draws]
            )
        if not npz_integrity:
            raise AssertionError(f"expanded NPZ integrity failed for seed {seed}")
        npz_records.append(
            {
                **_file_record(repository_root, npz_path),
                "array_integrity_passed": bool(npz_integrity),
            }
        )
        run: dict[str, object] = {
            "seed": seed,
            "checkpoint": str(checkpoint_path.relative_to(repository_root)),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "batch_size": 64,
            "test_window_count": len(origins),
            "test_origin_range": [int(origins[0]), int(origins[-1])],
            "last_batch_size": len(origins) % 64,
            "draws": draws,
            "primary_mean_of_draw_metrics": mean_of_draws,
            "max_raw_clipped_mars_station_score_se": max(
                max_station_score_se(mean_of_draws[variant]) for variant in VARIANTS
            ),
            "secondary_ensemble_metric_of_mean": {
                "role": "secondary only; does not replace mean-of-draw primary contrasts",
                "metrics": ensemble_metrics,
            },
            "legacy_descriptive": _legacy_descriptive(
                repository_root, checkpoint, seed, mean_of_draws
            ),
            "npz": str(npz_path.relative_to(repository_root)),
            "duration_seconds": time.perf_counter() - run_started,
        }
        runs.append(run)
        print(
            f"completed seed={seed}: max MC station-score SE="
            f"{run['max_raw_clipped_mars_station_score_se']:.8g}",
            flush=True,
        )
        del model, backbone, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    training_seed_summary = {
        variant: metric_summary(
            [metric_summary_means(run["primary_mean_of_draw_metrics"][variant]) for run in runs]
        )
        for variant in VARIANTS
    }
    training_seed_summary["paired"] = {
        name: metric_summary(
            [
                metric_summary_means(
                    run["primary_mean_of_draw_metrics"]["paired"][name]
                )
                for run in runs
            ]
        )
        for name in ("raw_minus_mars", "clipped_minus_mars", "raw_minus_clipped")
    }
    max_se = max(run["max_raw_clipped_mars_station_score_se"] for run in runs)
    repeat_prediction_max_abs = max(
        value
        for record in repeat_records
        for name, value in record["prediction_max_abs"].items()
        if name in VARIANTS
    )
    repeat_graph_hash_match = bool(
        len(repeat_records) == 1 and repeat_records[0]["graph_hash_match"]
    )
    batch_max_delta = max(record["max_station_score_delta"] for record in batch_records)
    graph_cache_passed = all(
        draw["graph_cache"]["all_passed"] for run in runs for draw in run["draws"]
    )
    target_origin_shape_passed = all(
        draw["verification"]["target_origins_shape_passed"]
        for run in runs
        for draw in run["draws"]
    )
    clip_identity_max_abs = max(
        draw["verification"]["clip_identity_max_abs"]
        for run in runs
        for draw in run["draws"]
    )
    correction_cross_draw_max_abs = max(
        draw["verification"]["correction_cross_draw_max_abs"]
        for run in runs
        for draw in run["draws"]
    )
    decomposition_max_error = max(
        draw["verification"]["decomposition_max_abs"]
        for run in runs
        for draw in run["draws"]
    )
    initial_integrity_passed = len(initial_integrity_records) == len(TRAINING_SEEDS) and all(
        record["target_origins_shapes_and_window_arrays_match"]
        and record["all_32_graph_hashes_match"]
        and record["draw0_metrics_and_paired_differences_match"]
        and record["draw0_window_loss_match"]
        and record["final_draw_count"] == DRAW_COUNT
        for record in initial_integrity_records
    )
    expanded_integrity_passed = (
        len(expanded_graph_checks) == 2 * len(TRAINING_SEEDS)
        and all(
            record["independent_hash_match"] and record["window_loss_finite"]
            for record in expanded_graph_checks
        )
        and len(npz_records) == len(TRAINING_SEEDS)
        and all(record["array_integrity_passed"] for record in npz_records)
    )
    checks = {
        "graph_cache_all_batches": graph_cache_passed,
        "initial_d32_integrity": initial_integrity_passed,
        "expanded_graph_and_array_integrity": expanded_integrity_passed,
        "repeat_graph_hash": repeat_graph_hash_match,
        "repeat_prediction": repeat_prediction_max_abs <= REPEAT_TOLERANCE,
        "batch32_64_station_score": batch_max_delta < BATCH_SCORE_TOLERANCE,
        "target_origins_shape": target_origin_shape_passed,
        "clip_identity": clip_identity_max_abs <= REPEAT_TOLERANCE,
        "correction_cross_draw_invariant": correction_cross_draw_max_abs == 0.0,
        "raw_clipped_mars_decomposition": decomposition_max_error <= 1e-10,
        "last_batch_whole_window_weighting": all(
            run["test_window_count"] == 2505 and run["last_batch_size"] == 9
            for run in runs
        ),
        "station_score_se": max_se < SE_TARGET,
    }
    verification = {
        "all_passed": all(checks.values()),
        "max_station_score_se": float(max_se),
        "repeat_graph_hash_match": repeat_graph_hash_match,
        "repeat_prediction_max_abs": float(repeat_prediction_max_abs),
        "batch32_64_max_station_score_delta": float(batch_max_delta),
        "checks": checks,
        "thresholds": {
            "station_score_se_exclusive": SE_TARGET,
            "repeat_prediction_max_abs_inclusive": REPEAT_TOLERANCE,
            "batch32_64_station_score_delta_exclusive": BATCH_SCORE_TOLERANCE,
        },
        "repeat": repeat_records,
        "batch32_64": batch_records,
        "initial_d32_integrity": initial_integrity_records,
        "expanded_graph_and_array_integrity": {
            "graph_draw_32_and_511_checks": expanded_graph_checks,
            "npz_records": npz_records,
            "passed": expanded_integrity_passed,
        },
        "clip_identity_max_abs": float(clip_identity_max_abs),
        "correction_cross_draw_max_abs": float(correction_cross_draw_max_abs),
        "decomposition_max_abs": float(decomposition_max_error),
        "last_batch_weighting": (
            "absolute errors are summed over every window and station in float64; "
            "the final 9-window batch contributes 9 windows, not an equal-weight batch mean"
        ),
    }
    report: dict[str, object] = {
        "protocol": {
            "name": PROTOCOL_NAME,
            "initial_draws": INITIAL_DRAW_COUNT,
            "draws": DRAW_COUNT,
            "expansion_reason": "observed MC-SE above threshold",
            "expansion_trigger": expansion_trigger,
            "expansion_rule": (
                "one-time transparent continuation from immutable D=32 snapshots; "
                "append base+index draws 32-511 without replacing or selecting any draw"
            ),
            "base_draw_seed": BASE_DRAW_SEED,
            "draw_seed_rule": "draw_seed = base_draw_seed + zero_based_draw_index",
            "draw_seeds": draw_seeds,
            "training_seeds": list(TRAINING_SEEDS),
            "graph_scope": "one newly generated checkpoint-by-draw adjacency, shared by all batches",
            "graph_rng": "torch.random.fork_rng; CPU and selected CUDA states restored after sampling",
            "primary_aggregation": (
                "within each draw compute raw/clipped/MARS metrics and paired metric differences; "
                "then equal-weight draws, then equal-weight training seeds"
            ),
            "within_draw_aggregation": (
                "entry/exit and h=1/2/3 computed from float64 sums over all windows and stations; "
                "overall is the equal mean of horizons and entry/exit"
            ),
            "prediction_definitions": {
                "B_d": "raw backbone output",
                "C": "direct pre-clipping model correction, never inferred as P_d-B_d",
                "P_d": "max(B_d+C,0)",
                "clipped": "max(B_d,0)",
            },
            "mc_uncertainty": (
                "sample SD(ddof=1)/sqrt(D) quantifies numerical graph-MC error only; "
                "it does not increase the training sample size"
            ),
            "training_seed_summary": "n=3 equal-weight run means; no pooling of 1536 draws",
            "paired_inference": "paired CI and Holm correction deferred; not performed",
            "batch_size": 64,
            "eval_mode": True,
            "no_grad": True,
        },
        "array_aggregation": {
            "prediction": "mean_d P_d [W,H,N,F], accumulated online in float64",
            "backbone": "mean_d B_d [W,H,N,F], accumulated online in float64",
            "clipped_backbone": "mean_d max(B_d,0) [W,H,N,F]",
            "correction": "mean_d direct pre-clip C [W,H,N,F], not P_d-B_d",
            "resume": (
                "float64 D=32 snapshot means are multiplied by 32 to restore sums; "
                "draws 32-511 are then accumulated once with equal weight"
            ),
            "target": "unchanged native-scale target [W,H,N,F]",
            "origins": "absolute FlowWindowDataset start indices [W], aligned to every array",
            "raw_window_mae": "[D,W,H,2], per draw/window/horizon/channel MAE over stations",
            "clipped_window_mae": "[D,W,H,2], same semantics for max(B_d,0)",
            "mars_window_mae": "[D,W,H,2], same semantics for P_d",
            "metric_of_mean_arrays": "secondary ensemble diagnostic only",
        },
        "primary_results": "runs[].primary_mean_of_draw_metrics and training_seed_summary",
        "runs": runs,
        "training_seed_summary": training_seed_summary,
        "verification": verification,
        "metadata": {
            "started_at": started_at,
            "ended_at": _utc_now(),
            "duration_seconds": time.perf_counter() - started,
            "device": str(device),
        },
    }
    save_json(output_json, report)

    ended_at = _utc_now()
    duration = time.perf_counter() - started
    input_paths = [
        config_path,
        resolve_path(repository_root, config["data"]["prepared_path"]),
        *[
            repository_root / "checkpoints" / f"mars_flow_mtgnn_shanghai_seed{seed}.pt"
            for seed in TRAINING_SEEDS
        ],
        *[
            repository_root / "outputs/preds" / f"mtgnn_shanghai_seed{seed}.npz"
            for seed in TRAINING_SEEDS
        ],
        initial_report_path,
        *[
            initial_prediction_dir / f"mtgnn_shanghai_seed{seed}.npz"
            for seed in TRAINING_SEEDS
        ],
    ]
    manifest = {
        "protocol": PROTOCOL_NAME,
        "initial_draws": INITIAL_DRAW_COUNT,
        "draws": DRAW_COUNT,
        "expansion_reason": "observed MC-SE above threshold",
        "expansion_trigger": expansion_trigger,
        "actual_command": [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
        "environment": {
            "interpreter": sys.executable,
            "python_version": sys.version,
            "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "device": str(device),
            "numpy_version": np.__version__,
            "nvidia_smi_at_start": nvidia_smi,
        },
        "git": {
            "branch": subprocess.check_output(
                ["git", "branch", "--show-current"], cwd=repository_root, text=True
            ).strip(),
            "head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repository_root, text=True
            ).strip(),
            "status_before": status_before,
            "status_after": subprocess.check_output(
                ["git", "status", "--short"], cwd=repository_root, text=True
            ),
            "code_diff": _source_diff(repository_root),
        },
        "seeds": {
            "training_seeds": list(TRAINING_SEEDS),
            "base_draw_seed": BASE_DRAW_SEED,
            "initial_draw_seeds": make_draw_seeds(INITIAL_DRAW_COUNT),
            "draw_seeds": draw_seeds,
        },
        "graph_sha256_by_training_seed_and_draw": graph_manifest,
        "inputs": [_file_record(repository_root, path) for path in input_paths],
        "outputs": [
            _file_record(repository_root, output_json),
            *npz_records,
        ],
        "preserved_d32_snapshot": [
            _file_record(repository_root, path) for path in initial_snapshot_paths
        ],
        "timing": {
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": duration,
            "per_run_seconds": {
                str(run["seed"]): run["duration_seconds"] for run in runs
            },
        },
        "verification_all_passed": verification["all_passed"],
    }
    save_json(manifest_json, manifest)
    print(json.dumps(verification, indent=2), flush=True)
    print(f"saved {output_json}", flush=True)
    print(f"saved {manifest_json}", flush=True)
    if not verification["all_passed"]:
        raise SystemExit(2)
    return report


if __name__ == "__main__":
    main()
