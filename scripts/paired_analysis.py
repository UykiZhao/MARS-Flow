"""Paired variant analysis with hierarchical moving-block bootstrap.

For each head variant, loads the matched frozen-backbone checkpoints
(base and variant, same seeds), computes per-window absolute-error series
on the test split, and reports the paired reduction (base minus variant,
positive favors the variant) with seed-level statistics and a two-stage
bootstrap: seeds are resampled with replacement, then circular moving
blocks of forecast-origin losses within each sampled run. Block length
follows the paper's pre-specified rule ceil(n_win ** (1/3)).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.agcrn_backbone import build_backbone
from mars_flow.backbone import freeze
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.features import build_context_features
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device


def _window_errors(
    checkpoint_path: Path,
    data,
    config: dict,
    device: torch.device,
    context_keep: object = None,
) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    needs_origins = bool(getattr(backbone, "requires_origins", False))
    station_features = (
        checkpoint["station_features"].cpu().numpy().astype(np.float32)
    )
    reliability = {
        name: values.cpu().numpy().astype(np.float32)
        for name, values in checkpoint["reliability"].items()
    }
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    context_features = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        reliability=reliability,
    )
    if context_keep != "keep_all_sentinel":
        from scripts.train_mars_flow import apply_context_keep

        context_features = apply_context_keep(context_features, context_keep)
    data_config = config["data"]
    _, _, test_loader, _ = make_loaders(
        data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context_features,
        return_index=needs_origins,
    )
    model = MARSFlow(
        model_config,
        backbone=backbone,
        station_features=station_features,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    errors: list[np.ndarray] = []
    with torch.no_grad():
        for batch in test_loader:
            history = batch[0].to(device)
            target = batch[1].to(device)
            context = batch[2].to(device) if len(batch) >= 3 and batch[2].numel() else None
            origins = batch[3].to(device) if len(batch) >= 4 else None
            output = model(history, context, origins=origins)
            per_window = (
                (output["prediction"] - target)
                .abs()
                .mean(dim=(1, 2, 3))
                .cpu()
                .numpy()
            )
            backbone_window = (
                (output["backbone_prediction"] - target)
                .abs()
                .mean(dim=(1, 2, 3))
                .cpu()
                .numpy()
            )
            errors.append(np.stack([per_window, backbone_window], axis=1))
    series = np.concatenate(errors, axis=0)
    return series  # [n_windows, 2] (head, backbone)


def _hierarchical_bootstrap(
    diffs_by_seed: list[np.ndarray],
    *,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    counts = [len(d) for d in diffs_by_seed]
    block = max(1, int(np.ceil(min(counts) ** (1.0 / 3.0))))
    estimates = np.empty(replicates)
    n_seeds = len(diffs_by_seed)
    for rep in range(replicates):
        chosen = rng.integers(0, n_seeds, size=n_seeds)
        total = 0.0
        weight = 0
        for seed_index in chosen:
            series = diffs_by_seed[seed_index]
            n = len(series)
            extended = np.concatenate([series, series[: block - 1]])
            starts = rng.integers(0, n, size=int(np.ceil(n / block)))
            blocks = [
                extended[s : s + block] for s in starts
            ]
            sample = np.concatenate(blocks)[:n]
            total += float(sample.mean()) * n
            weight += n
        estimates[rep] = total / max(weight, 1)
    return estimates


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--system", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["spatial", "station_bound", "horizon_bound", "gru_encoder", "spatial_station_bound"],
    )
    parser.add_argument("--base-prefix", type=str, default="mars_flow_agcrn")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(str(config.get("device", "auto")))
    data = load_prepared_data(
        resolve_path(repository_root, config["data"]["prepared_path"])
    )

    def checkpoint_path(prefix: str, seed: int) -> Path:
        return resolve_path(
            repository_root,
            Path(f"checkpoints/{prefix}_{args.system}_seed{seed}.pt"),
        )

    base_series: dict[int, np.ndarray] = {}
    backbone_series: dict[int, np.ndarray] = {}
    for seed in args.seeds:
        series = _window_errors(
            checkpoint_path(args.base_prefix, seed), data, config, device,
            context_keep="keep_all_sentinel",
        )
        base_series[seed] = series[:, 0]
        backbone_series[seed] = series[:, 1]
        print(
            f"base seed {seed}: head {series[:, 0].mean():.4f} "
            f"backbone {series[:, 1].mean():.4f}",
            flush=True,
        )

    rng = np.random.default_rng(20260916)
    report: dict[str, object] = {"system": args.system, "seeds": args.seeds, "variants": {}}

    def summarize(diff_by_seed: list[np.ndarray]) -> dict[str, object]:
        per_seed = [float(d.mean()) for d in diff_by_seed]
        estimates = _hierarchical_bootstrap(
            diff_by_seed, replicates=args.replicates, rng=rng
        )
        return {
            "per_seed": per_seed,
            "mean": float(np.mean(per_seed)),
            "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "ci95": [
                float(np.percentile(estimates, 2.5)),
                float(np.percentile(estimates, 97.5)),
            ],
            "block_length": max(
                1, int(np.ceil(min(len(d) for d in diff_by_seed) ** (1.0 / 3.0)))
            ),
        }

    report["base_vs_backbone"] = summarize(
        [backbone_series[s] - base_series[s] for s in args.seeds]
    )

    for variant in args.variants:
        from scripts.train_mars_flow import VARIANTS

        keep = VARIANTS.get(variant, {}).get("context_keep", "keep_all_sentinel")
        diff_by_seed = []
        variant_scores = []
        for seed in args.seeds:
            series = _window_errors(
                checkpoint_path(f"mars_flow_{variant}", seed), data, config, device,
                context_keep=keep,
            )
            head = series[:, 0]
            diff_by_seed.append(base_series[seed] - head)
            variant_scores.append(float(head.mean()))
            print(
                f"{variant} seed {seed}: head {head.mean():.4f} "
                f"(base {base_series[seed].mean():.4f})",
                flush=True,
            )
        report["variants"][variant] = {
            "scores": variant_scores,
            "score_mean": float(np.mean(variant_scores)),
            "score_sd": float(np.std(variant_scores, ddof=1))
            if len(variant_scores) > 1
            else 0.0,
            "paired_gain_vs_base": summarize(diff_by_seed),
        }

    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved paired analysis to {args.output}")
    return report


if __name__ == "__main__":
    main()
