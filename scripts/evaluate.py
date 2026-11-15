from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.backbone import build_backbone, freeze
from mars_flow.crossfit import checkpoint_evaluation_reliability
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.features import build_context_features
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.trainer import evaluate
from mars_flow.utils import (
    load_config,
    resolve_path,
    save_json,
    select_device,
)
from scripts.train_mars_flow import VARIANTS, apply_checkpoint_context_keep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a MARS-Flow checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mars_flow.yaml"),
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default=None,
        help="explicit variant override; use 'base' for legacy full-context "
        "checkpoints without variant metadata",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, float]:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(str(config.get("device", "auto")))
    data_config = config["data"]
    training_settings = config["training"]

    checkpoint_path = (
        resolve_path(repository_root, args.checkpoint)
        if args.checkpoint is not None
        else resolve_path(repository_root, training_settings["checkpoint"])
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    needs_origins = bool(getattr(backbone, "requires_origins", False))

    station_features = checkpoint["station_features"].cpu().numpy().astype(np.float32)
    reliability = checkpoint_evaluation_reliability(checkpoint)
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    context_features = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        reliability=reliability,
    )
    context_features = apply_checkpoint_context_keep(
        context_features, checkpoint, variant_override=args.variant
    )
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
    metrics = evaluate(model, test_loader, device)
    if args.output is not None:
        save_json(resolve_path(repository_root, args.output), metrics)
    print(metrics)
    return metrics


if __name__ == "__main__":
    main()
