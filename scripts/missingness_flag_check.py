"""Missingness-flag on/off check under the top-30 station-history blackout.

The context tensor reserves channels 12:16 for data-availability flags, which
are zero throughout training. This script evaluates frozen MARS-Flow
checkpoints under the zero-filled blackout twice -- once with the flag
channels at zero (as trained) and once with them set to one at the masked
stations -- and reports both station scores, so the on/off comparison in the
blackout section is backed by a stored artifact.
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
from mars_flow.data import (
    chronological_splits,
    load_prepared_data,
    make_loaders,
    training_observation_stop,
)
from mars_flow.features import build_context_features
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.outage_study import _build_imputers, _scores


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(str(config.get("device", "auto")))
    data_config = config["data"]
    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    history_steps = int(config["model"]["history_steps"])
    horizon_steps = int(config["model"]["horizon_steps"])
    window_count = len(data.values) - history_steps - horizon_steps + 1
    split_slices = chronological_splits(
        window_count,
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        horizon_steps=horizon_steps,
    )
    training_stop = training_observation_stop(
        split_slices[0],
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        observation_count=len(data.values),
    )
    target_values = data.values[history_steps:training_stop]
    demand = target_values.sum(axis=(0, 2))
    masked = np.argsort(-demand)[: args.top_k]
    masked.sort()

    results: dict[str, object] = {
        "protocol": {
            "top_k": int(args.top_k),
            "training_stop": int(training_stop),
            "masked_stations": [int(m) for m in masked],
            "flag_channels": "12:16 set to 1 at masked stations when on",
            "imputation": "zero",
        },
        "seeds": {},
    }

    for checkpoint_path in args.checkpoints:
        checkpoint_path = resolve_path(repository_root, checkpoint_path)
        seed_tag = checkpoint_path.stem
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
        model = MARSFlow(
            model_config,
            backbone=backbone,
            station_features=station_features,
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        zero_values = _build_imputers(
            data.values, data.time_keys, training_stop, masked, args.neighbors
        )["zero"]

        context_on = context_features.copy()
        context_on[:, :, masked, 12:16] = 1.0

        seed_results: dict[str, dict[str, float]] = {}
        for flag_name, context_in in (
            ("flag_off", context_features),
            ("flag_on", context_on),
        ):
            _, _, test_loader, _ = make_loaders(
                zero_values,
                history_steps=model_config.history_steps,
                horizon_steps=model_config.horizon_steps,
                batch_size=int(data_config["batch_size"]),
                train_ratio=float(data_config["train_ratio"]),
                validation_ratio=float(data_config["validation_ratio"]),
                num_workers=int(data_config.get("num_workers", 0)),
                context_features=context_in,
                return_index=needs_origins,
                target_values=data.values,
            )
            seed_results[flag_name] = _scores(model, test_loader, device, masked)
            print(
                f"{seed_tag} {flag_name}: global {seed_results[flag_name]['global']:.4f} "
                f"masked {seed_results[flag_name].get('masked', float('nan')):.4f}",
                flush=True,
            )
        results["seeds"][seed_tag] = seed_results

    save_json(resolve_path(repository_root, args.output), results)
    print(f"saved missingness-flag check to {args.output}")
    return results


if __name__ == "__main__":
    main()
