"""Input-stress robustness of MARS-Flow on Shanghai.

Stages the released Shanghai checkpoints (the tau=7.5 base heads and the
tau=50 loose-bound heads) through OD-input stresses and reports the
station-score shift against the clean feed:

* ``od_missing``: 35 % of the OD-derived entries zeroed (a fixed RNG mask
  over stations x OD channels);
* ``od_unavailable``: every OD-derived input zeroed;
* ``od_noise``: i.i.d. N(0, 0.1) noise added to the OD-derived inputs.

OD-derived inputs are the three OD static station features
(``station_features[:, 4:7]``) and the three OD context channels (9:12),
which are rebuilt from the perturbed station features; nothing else is
touched and no model is retrained. Writes ``outputs/robustness_study.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.agcrn_backbone import build_backbone
from mars_flow.backbone import freeze
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.features import build_context_features
from mars_flow.metrics import flow_metrics
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device

STRESS_SEED = 20260919


def _score_with_station_features(
    checkpoint: dict, data, config: dict, device: torch.device,
    station_features: np.ndarray,
) -> float:
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    reliability = {
        name: values.cpu().numpy().astype(np.float32)
        for name, values in checkpoint["reliability"].items()
    }
    context = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        reliability=reliability,
    )
    data_config = config["data"]
    _, _, test_loader, _ = make_loaders(
        data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context,
    )
    model = MARSFlow(
        model_config, backbone=backbone, station_features=station_features
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for history, target, context_batch in test_loader:
            output = model(
                history.to(device), context_batch.to(device)
            )
            predictions.append(output["prediction"].cpu().numpy())
            targets.append(target.numpy())
    del model, backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return flow_metrics(np.concatenate(predictions), np.concatenate(targets))[
        "station_score"
    ]


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/agcrn_shanghai.yaml"))
    parser.add_argument("--system", type=str, default="shanghai")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--base-prefix", type=str, default="mars_flow_agcrn")
    parser.add_argument("--loose-prefix", type=str, default="mars_flow_loose_bound")
    parser.add_argument("--output", type=Path, default=Path("outputs/robustness_study.json"))
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(str(config.get("device", "auto")))
    data = load_prepared_data(
        resolve_path(repository_root, config["data"]["prepared_path"])
    )

    rng = np.random.default_rng(STRESS_SEED)
    report: dict[str, object] = {"system": args.system, "panels": {}}

    for panel, prefix in (("tau7.5", args.base_prefix), ("tau50", args.loose_prefix)):
        rows: dict[str, dict[str, object]] = {}
        for seed in args.seeds:
            checkpoint_path = resolve_path(
                repository_root,
                f"checkpoints/{prefix}_{args.system}_seed{seed}.pt",
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            station_features = (
                checkpoint["station_features"].cpu().numpy().astype(np.float32)
            )
            clean = float(
                checkpoint["summary"]["test_metrics"]["station_score"]
            )

            variants: dict[str, np.ndarray] = {}
            # OD missing: keep 65 % of the OD entries.
            keep = (rng.random(station_features[:, 4:7].shape) < 0.65).astype(
                np.float32
            )
            missing = station_features.copy()
            missing[:, 4:7] *= keep
            variants["od_missing"] = missing
            # OD unavailable.
            unavailable = station_features.copy()
            unavailable[:, 4:7] = 0.0
            variants["od_unavailable"] = unavailable
            # OD noise.
            noisy = station_features.copy()
            noisy[:, 4:7] += rng.normal(
                0.0, 0.1, station_features[:, 4:7].shape
            ).astype(np.float32)
            variants["od_noise"] = noisy

            for name, perturbed in variants.items():
                score = _score_with_station_features(
                    checkpoint, data, config, device, perturbed
                )
                rows.setdefault(name, {"per_seed": {}})["per_seed"][str(seed)] = {
                    "stressed": score,
                    "clean": clean,
                    "shift": score - clean,
                }
                print(
                    f"{panel} seed {seed} {name}: {score:.4f} "
                    f"(clean {clean:.4f}, shift {score - clean:+.4f})",
                    flush=True,
                )
            del checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()

        panel_summary: dict[str, object] = {}
        for name, row in rows.items():
            shifts = [v["shift"] for v in row["per_seed"].values()]
            panel_summary[name] = {
                "per_seed": row["per_seed"],
                "shift_mean": float(np.mean(shifts)),
                "shift_sd": float(np.std(shifts, ddof=1)),
            }
        report["panels"][panel] = panel_summary

    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved robustness study to {args.output}")
    return report


if __name__ == "__main__":
    main()
