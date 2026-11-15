"""Paired Round-1 Batch-2 analyses over dumped or restored test predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.data import chronological_splits, load_prepared_data
from mars_flow.features import build_context_features
from mars_flow.model import MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.paired_analysis import _hierarchical_bootstrap, _window_errors
from scripts.train_mars_flow import VARIANTS

RNG_SEED = 20260916


def _dump(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        prediction = np.asarray(payload["prediction"], dtype=np.float64)
        target = np.asarray(payload["target"], dtype=np.float64)
        origins = np.asarray(payload["origins"], dtype=np.int64)
    losses = np.abs(np.clip(prediction, 0.0, None) - target).mean(axis=(1, 2, 3))
    if not np.isfinite(losses).all():
        raise ValueError(f"non-finite window losses in {path}")
    return losses, target, origins


def _summary(
    diffs: list[np.ndarray], *, replicates: int, rng: np.random.Generator
) -> dict[str, object]:
    per_seed = [float(values.mean()) for values in diffs]
    estimates = _hierarchical_bootstrap(diffs, replicates=replicates, rng=rng)
    return {
        "per_seed": per_seed,
        "mean": float(np.mean(per_seed)),
        "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
        "ci95": [
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
        ],
        "block_length": max(
            1, int(np.ceil(min(len(values) for values in diffs) ** (1.0 / 3.0)))
        ),
    }


def _checkpoint_series(
    repo: Path,
    path: str,
    *,
    data,
    config: dict,
    device: torch.device,
    variant: str,
) -> np.ndarray:
    keep = VARIANTS.get(variant, {}).get("context_keep", "keep_all_sentinel")
    series = _window_errors(
        resolve_path(repo, Path(path)), data, config, device, context_keep=keep
    )
    if not np.isfinite(series).all():
        raise ValueError(f"non-finite window losses from {path}")
    return series[:, 0]


def fixed15_path_contract(tier: str, system: str) -> tuple[str, str, str]:
    """Return config, learned-checkpoint system tag, and fixed dump prefix tag."""
    config = (
        f"configs/agcrn_{system}.yaml" if tier == "agcrn" else
        ("configs/mars_flow.yaml" if system == "shanghai" else "configs/hangzhou.yaml")
    )
    weak_tags = {"shanghai": "grush", "hangzhou": "gruhz"}
    checkpoint_tag = system if tier == "agcrn" else weak_tags[system]
    dump_tag = f"agcrn_{system}" if tier == "agcrn" else weak_tags[system]
    return config, checkpoint_tag, dump_tag


def fixed15_analysis(args: argparse.Namespace, repo: Path) -> dict[str, object]:
    config_relative, system_tag, dump_tag = fixed15_path_contract(
        args.tier, args.system
    )
    config = load_config(repo / config_relative)
    data = load_prepared_data(
        resolve_path(repo, config["data"]["prepared_path"])
    )
    device = select_device(args.device)
    history_steps = int(config["model"]["history_steps"])
    horizon_steps = int(config["model"]["horizon_steps"])
    n_all = len(data.values) - history_steps - horizon_steps + 1
    _, _, test_slice = chronological_splits(
        n_all, train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=horizon_steps,
    )
    expected_origins = np.arange(test_slice.start, test_slice.stop, dtype=np.int64)
    rng = np.random.default_rng(RNG_SEED)
    report: dict[str, object] = {
        "comparison": "fixed_tau15_vs_learned_2tau_envelope",
        "system": args.system,
        "tier": args.tier,
        "seeds": args.seeds,
        "difference_sign": "fixed15 minus learned; positive favors learned",
        "protocol": {
            "config": config_relative,
            "data_batch_size": int(config["data"]["batch_size"]),
            "fixed_dump_and_learned_analysis_use_same_config": True,
            "metric_parity_tolerance": 1e-3,
        },
        "variants": {},
    }
    for seed in args.seeds:
        fixed_path = repo / "outputs/round1/preds/fixed15" / (
            f"fixed15_{dump_tag}_seed{seed}.npz"
        )
        fixed, target, origins = _dump(fixed_path)
        if not np.array_equal(origins, expected_origins):
            raise AssertionError(f"fixed dump origins mismatch for {dump_tag} seed {seed}")
        dump_report_path = repo / "outputs/round1/preds/fixed15" / (
            f"fixed15_{dump_tag}_dump_report.json"
        )
        with dump_report_path.open(encoding="utf-8") as handle:
            dump_report = json.load(handle)
        if (
            dump_report.get("config") != config_relative
            or int(dump_report.get("data_batch_size", -1)) != int(config["data"]["batch_size"])
            or seed not in dump_report.get("seeds", [])
        ):
            raise AssertionError(f"dump config/batch/seed mismatch for {dump_tag} seed {seed}")
        metrics_path = repo / "outputs/round1/metrics/fixed15" / (
            f"fixed15_{dump_tag}_seed{seed}.json"
        )
        with metrics_path.open(encoding="utf-8") as handle:
            training_metrics = json.load(handle)
        reference_score = float(training_metrics["test_metrics"]["station_score"])
        metric_delta = abs(float(fixed.mean()) - reference_score)
        if metric_delta >= 1e-3:
            raise AssertionError(f"fixed dump metric parity failed for {dump_tag} seed {seed}")
        report.setdefault("fixed15_scores", {})[str(seed)] = float(fixed.mean())
        for variant in args.variants:
            checkpoint = (
                f"checkpoints/mars_flow_{variant}_{system_tag}_seed{seed}.pt"
            )
            learned = _checkpoint_series(
                repo, checkpoint, data=data, config=config, device=device,
                variant=variant,
            )
            row = report["variants"].setdefault(
                variant, {"per_seed": {}, "_diffs": []}
            )
            row["per_seed"][str(seed)] = {
                "fixed15": float(fixed.mean()),
                "learned": float(learned.mean()),
            }
            row["_diffs"].append(fixed - learned)
            if len(learned) != len(fixed):
                raise ValueError(f"window mismatch for {checkpoint}")
            report.setdefault("_alignment", {})[str(seed)] = {
                "target_shape": list(target.shape),
                "origin_first_last": [int(origins[0]), int(origins[-1])],
                "origins_match_expected_test_split": True,
                "origins_sha256": hashlib.sha256(origins.tobytes()).hexdigest(),
                "window_count": len(origins),
                "learned_window_count_matches": True,
                "fixed_metric_from_dump": float(fixed.mean()),
                "fixed_metric_from_training": reference_score,
                "metric_absolute_delta": metric_delta,
                "config": config_relative,
                "data_batch_size": int(config["data"]["batch_size"]),
            }
    for variant, row in report["variants"].items():
        diffs = row.pop("_diffs")
        row["score_mean"] = {
            "fixed15": float(np.mean(list(report["fixed15_scores"].values()))),
            "learned": float(np.mean([
                value["learned"] for value in row["per_seed"].values()
            ])),
        }
        row["paired_difference"] = _summary(
            diffs, replicates=args.replicates, rng=rng
        )
    report["alignment"] = report.pop("_alignment")
    save_json(resolve_path(repo, args.output), report)
    return report


def _zero_od_audit(repo: Path, data, seeds: list[int]) -> dict[str, object]:
    rows: dict[str, object] = {}
    for seed in seeds:
        path = repo / "outputs/round1/checkpoints/no_od" / (
            f"no_od_agcrn_shanghai_seed{seed}.pt"
        )
        checkpoint = torch.load(path, map_location="cpu")
        station = checkpoint["station_features"].numpy().astype(np.float32)
        model_config = MARSFlowConfig(**checkpoint["model_config"])
        count = model_config.history_steps + model_config.horizon_steps + 1
        reliability = {
            name: value.numpy().astype(np.float32)
            for name, value in checkpoint["reliability"].items()
        }
        context = build_context_features(
            values=data.values[:count],
            time_keys=data.time_keys[:count],
            station_features=station,
            history_steps=model_config.history_steps,
            horizon_steps=model_config.horizon_steps,
            reliability=reliability,
        )
        static_zero = bool(np.count_nonzero(station[:, 4:7]) == 0)
        context_zero = bool(np.count_nonzero(context[..., 9:12]) == 0)
        if not static_zero or not context_zero:
            raise AssertionError(f"no-OD dual-path audit failed for seed {seed}")
        rows[str(seed)] = {
            "checkpoint": str(path.relative_to(repo)),
            "variant": checkpoint["summary"].get("variant"),
            "zero_od": checkpoint["summary"].get("zero_od"),
            "static_od_zero": static_zero,
            "context_od_zero": context_zero,
        }
    return rows


def no_od_analysis(args: argparse.Namespace, repo: Path) -> dict[str, object]:
    if args.system != "shanghai" or args.tier != "agcrn":
        raise ValueError("the Batch-2 no-OD arm is Shanghai AGCRN only")
    config = load_config(repo / "configs/agcrn_shanghai.yaml")
    data = load_prepared_data(repo / "data/metroflow.npz")
    device = select_device(args.device)
    rng = np.random.default_rng(RNG_SEED)
    diffs = {"base_minus_no_od": [], "no_context_minus_no_od": []}
    report: dict[str, object] = {
        "comparison": "true_no_od_vs_base_and_no_context",
        "system": "shanghai",
        "seeds": args.seeds,
        "difference_sign": "reference minus no_od; positive favors no_od",
        "per_seed": {},
        "zero_od_audit": _zero_od_audit(repo, data, args.seeds),
    }
    for seed in args.seeds:
        no_od, target, origins = _dump(
            repo / "outputs/round1/preds/no_od" / f"no_od_agcrn_shanghai_seed{seed}.npz"
        )
        base, base_target, base_origins = _dump(
            repo / f"outputs/preds/agcrn_shanghai_seed{seed}.npz"
        )
        if not np.array_equal(origins, base_origins) or not np.allclose(
            target, base_target, atol=1e-5
        ):
            raise AssertionError(f"base/no-OD dump alignment failed for seed {seed}")
        no_context = _checkpoint_series(
            repo, f"checkpoints/mars_flow_no_context_shanghai_seed{seed}.pt",
            data=data, config=config, device=device, variant="no_context",
        )
        diffs["base_minus_no_od"].append(base - no_od)
        diffs["no_context_minus_no_od"].append(no_context - no_od)
        report["per_seed"][str(seed)] = {
            "base": float(base.mean()),
            "no_context": float(no_context.mean()),
            "no_od": float(no_od.mean()),
        }
    report["paired"] = {
        name: _summary(values, replicates=args.replicates, rng=rng)
        for name, values in diffs.items()
    }
    save_json(resolve_path(repo, args.output), report)
    return report


def main(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", choices=["fixed15", "no_od"])
    parser.add_argument("--system", required=True, choices=["shanghai", "hangzhou"])
    parser.add_argument("--tier", required=True, choices=["agcrn", "gru"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--variants", nargs="+",
        default=["station_bound", "station_horizon_bound", "spatial_station_bound"],
    )
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    if args.comparison == "fixed15":
        return fixed15_analysis(args, repo)
    return no_od_analysis(args, repo)


if __name__ == "__main__":
    main()
