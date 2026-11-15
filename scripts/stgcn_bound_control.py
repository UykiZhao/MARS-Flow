"""R2-6 STGCN Shanghai bound-control report from existing prediction dumps.

The six new heads are trained with :func:`training_command`; historical STGCN
backbones and base heads are read-only inputs. This script performs no training
and writes only the requested report below ``outputs/round1``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.backbone import build_backbone
from mars_flow.data import chronological_splits, load_prepared_data
from mars_flow.metrics import flow_metrics
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, save_json
from scripts.paired_analysis import _hierarchical_bootstrap

REPO = Path(__file__).resolve().parents[1]
SYSTEM = "shanghai"
BACKBONE = "stgcn"
SEEDS = [1, 2, 3]
ARMS = ("base", "fixed15", "station_bound")
NEW_ARMS = ("fixed15", "station_bound")
CONFIG = Path("configs/stgcn_shanghai.yaml")
AGCRN_CONFIG = Path("configs/agcrn_shanghai.yaml")
ROUND1 = Path("outputs/round1")
ARTIFACT_DIR = "stgcn_bound_control"
REPORT_PATH = ROUND1 / "json/stgcn_bound_control_shanghai.json"
OD_CACHE = ROUND1 / "cache/od_prior_metroflow.npz"
RNG_SEED = 20260916
BOOTSTRAP_REPLICATES = 10000
BLOCK_LENGTH = 14
CAP_THRESHOLD = 0.999
PARITY_TOLERANCE = 1e-3


def _prefix(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return f"{arm}_stgcn_shanghai"


def artifact_paths(arm: str, seed: int) -> dict[str, Path]:
    """Return read-only inputs and round1 outputs for one arm and seed."""
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    prefix = _prefix(arm)
    root = ROUND1 / ARTIFACT_DIR
    historical = arm == "base"
    checkpoint = (
        Path(f"checkpoints/mars_flow_stgcn_shanghai_seed{seed}.pt")
        if historical
        else root / "checkpoints" / f"{prefix}_seed{seed}.pt"
    )
    metrics = (
        Path(f"outputs/metrics_stgcn_shanghai_seed{seed}.json")
        if historical
        else root / "metrics" / f"{prefix}_seed{seed}.json"
    )
    return {
        "backbone": Path(f"checkpoints/stgcn_shanghai_seed{seed}.pt"),
        "checkpoint": checkpoint,
        "metrics": metrics,
        "dump": root / "preds" / f"{prefix}_seed{seed}.npz",
        "dump_report": root / "preds" / f"{prefix}_dump_report.json",
        "training_log": root / "logs" / f"train_{prefix}_seed{seed}.log",
        "dump_log": root / "logs" / f"dump_{prefix}.log",
    }


def training_command(arm: str, seed: int) -> list[str]:
    """Construct the exact head-training command used by the three GPU workers."""
    if arm not in NEW_ARMS:
        raise ValueError("base is reused; only fixed15/station_bound are trained")
    paths = artifact_paths(arm, seed)
    variant = "station_bound" if arm == "station_bound" else "base"
    command = [
        sys.executable,
        "train.py",
        "--config", str(CONFIG),
        "--seed", str(seed),
        "--variant", variant,
        "--backbone-checkpoint", str(paths["backbone"]),
        "--checkpoint", str(paths["checkpoint"]),
        "--metrics", str(paths["metrics"]),
        "--od-cache", str(OD_CACHE),
    ]
    if arm == "fixed15":
        command += ["--residual-bound", "15"]
    return command


def dump_command(arm: str) -> list[str]:
    """Construct one three-seed dump command, including legacy-base override."""
    paths = artifact_paths(arm, SEEDS[0])
    variant = "station_bound" if arm == "station_bound" else "base"
    return [
        sys.executable,
        "scripts/dump_test_predictions.py",
        "--config", str(CONFIG),
        "--seeds", *map(str, SEEDS),
        "--checkpoint-pattern", str(paths["checkpoint"]).replace("seed1", "seed{seed}"),
        "--output-dir", str(paths["dump"].parent),
        "--output-prefix", _prefix(arm),
        "--report-name", paths["dump_report"].name,
        "--variant", variant,
    ]


def detailed_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    """Overall station/entry/exit metrics and metrics at each forecast horizon."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError("prediction/target must have matching [W,H,N,F] shapes")
    result: dict[str, object] = dict(flow_metrics(prediction, target))
    result["horizon"] = [
        flow_metrics(prediction[:, index], target[:, index])
        for index in range(prediction.shape[1])
    ]
    return result


def load_dump(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        result = {
            name: np.asarray(payload[name])
            for name in ("prediction", "correction", "target", "origins")
        }
    expected = result["prediction"].shape
    if result["prediction"].ndim != 4 or result["correction"].shape != expected:
        raise ValueError(f"invalid prediction/correction shapes in {path}")
    if result["target"].shape != expected or result["origins"].shape != (expected[0],):
        raise ValueError(f"invalid target/origin shapes in {path}")
    for name, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite {name} in {path}")
    return result


def aligned_window_losses(
    reference: dict[str, np.ndarray], other: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Return same-origin MAE series after exact origin/target alignment checks."""
    if not np.array_equal(reference["origins"], other["origins"]):
        raise ValueError("paired dumps have different forecast origins")
    if not np.array_equal(reference["target"], other["target"]):
        raise ValueError("paired dumps have different targets")

    def losses(dump: dict[str, np.ndarray]) -> np.ndarray:
        prediction = dump["prediction"].astype(np.float64)
        target = dump["target"].astype(np.float64)
        return np.abs(np.clip(prediction, 0.0, None) - target).mean(axis=(1, 2, 3))

    return losses(reference), losses(other)


def cap_binding(
    correction: np.ndarray, bound: np.ndarray, *, threshold: float = CAP_THRESHOLD
) -> dict[str, object]:
    """Compute pre-fixed |correction|/B hits with NumPy broadcast semantics."""
    correction = np.asarray(correction)
    bound = np.asarray(bound, dtype=np.float64)
    if correction.ndim != 4 or correction.shape[-1] < 1:
        raise ValueError("correction must have shape [windows,horizon,stations,features]")
    if not np.isfinite(correction).all() or not np.isfinite(bound).all() or np.any(bound <= 0):
        raise ValueError("correction and positive bound must be finite")
    try:
        ratio = np.abs(correction.astype(np.float64)) / bound
    except ValueError as error:
        raise ValueError("bound is not broadcastable to correction") from error
    if ratio.shape != correction.shape:
        raise ValueError("bound broadcasting changed the correction shape")
    hits = ratio >= threshold
    hit_elements = int(hits.sum())
    station_hits = hits.any(axis=(0, 1, 3))
    return {
        "threshold": float(threshold),
        "element_count": int(hits.size),
        "hit_element_count": hit_elements,
        "element_fraction": float(hit_elements / hits.size),
        "station_count": int(station_hits.size),
        "hit_station_count": int(station_hits.sum()),
        "hit_station_fraction": float(station_hits.mean()),
        "max_correction_to_bound_ratio": float(ratio.max()),
        "bound_min": float(bound.min()),
        "bound_max": float(bound.max()),
    }


def checkpoint_bound(checkpoint_path: Path) -> tuple[np.ndarray, dict[str, object]]:
    """Evaluate MARSFlow.current_bound(), including learned bound_raw values."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], torch.device("cpu")
    )
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    model = MARSFlow(model_config, backbone, checkpoint["station_features"].numpy())
    model.load_state_dict(checkpoint["model_state"])
    bound = model.current_bound().detach().cpu().numpy().astype(np.float64)
    metadata = {
        "bound_scope": model_config.bound_scope,
        "residual_bound": model_config.residual_bound,
        "bound_envelope": model_config.bound_envelope,
        "bound_shape": list(bound.shape),
    }
    return bound, metadata


def paired_summary(
    differences: list[np.ndarray], *, replicates: int, rng: np.random.Generator
) -> dict[str, object]:
    """Summarize reference-minus-learned loss, so positive favors learned."""
    if len(differences) != len(SEEDS) or any(
        not len(values) or not np.isfinite(values).all() for values in differences
    ):
        raise ValueError("paired differences require three finite non-empty seeds")
    per_seed = [float(values.mean()) for values in differences]
    block = max(1, int(np.ceil(min(map(len, differences)) ** (1.0 / 3.0))))
    if block != BLOCK_LENGTH:
        raise ValueError(f"pre-fixed analysis requires block {BLOCK_LENGTH}, got {block}")
    estimates = _hierarchical_bootstrap(differences, replicates=replicates, rng=rng)
    if not np.isfinite(estimates).all():
        raise ValueError("non-finite bootstrap estimate")
    return {
        "sign": "reference minus station_bound; positive favors station_bound",
        "per_seed": per_seed,
        "mean": float(np.mean(per_seed)),
        "sd": float(np.std(per_seed, ddof=1)),
        "ci95": [
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
        ],
        "replicates": int(replicates),
        "rng_seed": RNG_SEED,
        "block_length": block,
    }


def _same_state(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> bool:
    return set(left) == set(right) and all(torch.equal(left[key], right[key]) for key in left)


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _expected_origins(repo: Path) -> np.ndarray:
    config = load_config(repo / CONFIG)
    data = load_prepared_data(repo / config["data"]["prepared_path"])
    history = int(config["model"]["history_steps"])
    horizon = int(config["model"]["horizon_steps"])
    count = len(data.values) - history - horizon + 1
    _, _, test = chronological_splits(
        count,
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=horizon,
    )
    return np.arange(test.start, test.stop, dtype=np.int64)


def _protocol_matches_agcrn(repo: Path) -> bool:
    stgcn = load_config(repo / CONFIG)
    agcrn = load_config(repo / AGCRN_CONFIG)
    data_keys = (
        "prepared_path", "od_path", "train_ratio", "validation_ratio",
        "batch_size", "num_workers",
    )
    training_keys = (
        "residual_pretrain_epochs", "epochs", "learning_rate", "weight_decay",
        "gradient_clip", "patience", "batch_size",
    )
    return (
        all(stgcn["data"][key] == agcrn["data"][key] for key in data_keys)
        and stgcn["model"] == agcrn["model"]
        and all(stgcn["training"][key] == agcrn["training"][key] for key in training_keys)
    )


def build_report(repo: Path = REPO, *, replicates: int = BOOTSTRAP_REPLICATES) -> dict[str, object]:
    if replicates != BOOTSTRAP_REPLICATES:
        raise ValueError(f"formal report requires {BOOTSTRAP_REPLICATES} bootstrap replicates")
    expected_origins = _expected_origins(repo)
    arms: dict[str, object] = {arm: {"per_seed": {}} for arm in ARMS}
    new_training_runs: list[dict[str, object]] = []
    differences = {"fixed15_minus_station_bound": [], "base_minus_station_bound": []}
    metric_parity: list[bool] = []
    backbone_reuse: list[bool] = []
    window_alignment: list[bool] = []
    rng = np.random.default_rng(RNG_SEED)

    for seed in SEEDS:
        dumps = {arm: load_dump(repo / artifact_paths(arm, seed)["dump"]) for arm in ARMS}
        raw_backbone = torch.load(repo / artifact_paths("base", seed)["backbone"], map_location="cpu")
        if int(raw_backbone.get("metadata", {}).get("seed", -1)) != seed:
            raise ValueError(f"backbone seed mismatch: {seed}")
        for arm in ARMS:
            paths = artifact_paths(arm, seed)
            dump = dumps[arm]
            aligned = np.array_equal(dump["origins"], expected_origins)
            if not aligned:
                raise ValueError(f"unexpected test origins for {arm} seed {seed}")
            checkpoint = torch.load(repo / paths["checkpoint"], map_location="cpu")
            summary = checkpoint["summary"]
            metrics_json = _json(repo / paths["metrics"])
            if summary != metrics_json:
                raise ValueError(f"checkpoint/metrics summary mismatch for {arm} seed {seed}")
            expected_scope = "station" if arm == "station_bound" else "global"
            expected_bound = 15.0 if arm == "fixed15" else 7.5
            model_config = checkpoint["model_config"]
            if model_config["bound_scope"] != expected_scope or float(model_config["residual_bound"]) != expected_bound:
                raise ValueError(f"bound configuration mismatch for {arm} seed {seed}")
            reused = (
                checkpoint["backbone_config"] == raw_backbone["config"]
                and _same_state(checkpoint["backbone_state"], raw_backbone["model_state"])
            )
            if not reused:
                raise ValueError(f"historical backbone was not reused for {arm} seed {seed}")
            backbone_reuse.append(reused)
            detailed = detailed_metrics(dump["prediction"], dump["target"])
            reference = summary["test_metrics"]
            deltas = {
                key: abs(float(detailed[key]) - float(reference[key]))
                for key in ("station_score", "entry_mae", "exit_mae")
            }
            parity = max(deltas.values()) < PARITY_TOLERANCE
            if not parity:
                raise ValueError(f"dump metric parity failed for {arm} seed {seed}: {deltas}")
            metric_parity.append(parity)
            bound, bound_metadata = checkpoint_bound(repo / paths["checkpoint"])
            cap = cap_binding(dump["correction"], bound)
            cap["broadcast_semantics"] = (
                "station B[1,1,N,1] broadcasts over windows, horizons, and entry/exit"
                if arm == "station_bound"
                else "global scalar B[1,1,1,1] broadcasts over windows, horizons, stations, and entry/exit"
            )
            cap.update(bound_metadata)
            row = {
                "metrics": detailed,
                "cap_binding": cap,
                "paths": {key: str(value) for key, value in paths.items()},
                "parity": {
                    "passed": parity,
                    "tolerance": PARITY_TOLERANCE,
                    "absolute_delta": deltas,
                    "historical_backbone_state_reused": reused,
                    "test_origins_match": aligned,
                },
                "reused_existing_head": arm == "base",
            }
            arms[arm]["per_seed"][str(seed)] = row
            if arm in NEW_ARMS:
                command = training_command(arm, seed)
                new_training_runs.append({
                    "arm": arm,
                    "seed": seed,
                    "gpu": seed - 1,
                    "environment": {"CUDA_VISIBLE_DEVICES": str(seed - 1), "PYTHONDONTWRITEBYTECODE": "1"},
                    "command": command,
                    "command_shell": shlex.join(command),
                    "outputs": [str(paths["checkpoint"]), str(paths["metrics"])],
                    "log": str(paths["training_log"]),
                    "runtime": summary["timing"],
                })
        fixed, learned = aligned_window_losses(dumps["fixed15"], dumps["station_bound"])
        base, learned_from_base = aligned_window_losses(dumps["base"], dumps["station_bound"])
        if not np.array_equal(learned, learned_from_base):
            raise ValueError(f"learned loss pairing mismatch for seed {seed}")
        differences["fixed15_minus_station_bound"].append(fixed - learned)
        differences["base_minus_station_bound"].append(base - learned)
        window_alignment.extend([
            np.array_equal(dumps["base"]["origins"], dumps["fixed15"]["origins"]),
            np.array_equal(dumps["base"]["origins"], dumps["station_bound"]["origins"]),
            np.array_equal(dumps["base"]["target"], dumps["fixed15"]["target"]),
            np.array_equal(dumps["base"]["target"], dumps["station_bound"]["target"]),
        ])

    paired = {
        name: paired_summary(values, replicates=replicates, rng=rng)
        for name, values in differences.items()
    }
    dump_runs = []
    for gpu, arm in enumerate(ARMS):
        paths = artifact_paths(arm, SEEDS[0])
        command = dump_command(arm)
        dump_report = _json(repo / paths["dump_report"])
        dump_runs.append({
            "arm": arm,
            "gpu": gpu,
            "environment": {"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONDONTWRITEBYTECODE": "1"},
            "command": command,
            "command_shell": shlex.join(command),
            "outputs": [str(artifact_paths(arm, seed)["dump"]) for seed in SEEDS]
            + [str(paths["dump_report"])],
            "log": str(paths["dump_log"]),
            "runtime": dump_report["timing"],
        })
    protocol_ok = _protocol_matches_agcrn(repo)
    verification = {
        "six_new_heads_completed": len(new_training_runs) == 6,
        "base_and_backbones_reused_not_retrained": all(backbone_reuse),
        "metric_parity": all(metric_parity) and len(metric_parity) == 9,
        "same_window_alignment": all(window_alignment),
        "head_protocol_matches_agcrn": protocol_ok,
        "bootstrap_protocol": all(
            row["replicates"] == BOOTSTRAP_REPLICATES
            and row["rng_seed"] == RNG_SEED
            and row["block_length"] == BLOCK_LENGTH
            for row in paired.values()
        ),
        "cap_threshold_pre_fixed": CAP_THRESHOLD == 0.999,
    }
    verification["all_passed"] = all(verification.values())
    return {
        "system": SYSTEM,
        "backbone": BACKBONE,
        "seeds": SEEDS,
        "arms": arms,
        "paired": paired,
        "new_training_runs": new_training_runs,
        "dump_runs": dump_runs,
        "protocol": {
            "config": str(CONFIG),
            "agcrn_reference_config": str(AGCRN_CONFIG),
            "split": "chronological train/validation/test = 0.7/0.1/0.2",
            "head_optimizer": "AdamW; existing train.py/fit configuration",
            "base_checkpoint_reuse": "checkpoints/mars_flow_stgcn_shanghai_seed{seed}.pt",
            "backbone_checkpoint_reuse": "checkpoints/stgcn_shanghai_seed{seed}.pt",
            "new_head_count": 6,
            "metric_parity_tolerance": PARITY_TOLERANCE,
            "bootstrap": {
                "replicates": BOOTSTRAP_REPLICATES,
                "rng_seed": RNG_SEED,
                "block_length": BLOCK_LENGTH,
                "method": "two-stage seed resampling and circular moving-block",
            },
            "cap_binding": {
                "rule": "|correction|/B >= 0.999",
                "hit_station": "a station with at least one hit over windows, horizons, and entry/exit",
                "station_bound_formula": "B = residual_bound * bound_envelope * sigmoid(bound_raw), evaluated by current_bound()",
            },
            "comparison_order": list(differences),
            "window_count": int(len(expected_origins)),
            "origin_first_last": [int(expected_origins[0]), int(expected_origins[-1])],
        },
        "outputs": {
            "report": str(REPORT_PATH),
            "artifact_root": str(ROUND1 / ARTIFACT_DIR),
        },
        "verification": verification,
    }


def _assert_finite(payload: object) -> None:
    if isinstance(payload, dict):
        for value in payload.values():
            _assert_finite(value)
    elif isinstance(payload, list):
        for value in payload:
            _assert_finite(value)
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise ValueError("report contains a non-finite number")


def main(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args(argv)
    output = args.output
    if output.is_absolute() or output.parts[:2] != ("outputs", "round1") or ".." in output.parts:
        raise ValueError("report output must be a relative path below outputs/round1")
    started = time.perf_counter()
    report = build_report(replicates=args.replicates)
    report["analysis"] = {
        "command": [sys.executable, "scripts/stgcn_bound_control.py", "--output", str(output), "--replicates", str(args.replicates)],
        "runtime_seconds": time.perf_counter() - started,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report["outputs"]["report"] = str(output)
    _assert_finite(report)
    save_json(REPO / output, report)
    print(json.dumps({
        "output": str(output),
        "verification": report["verification"],
        "paired": report["paired"],
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
