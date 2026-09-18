from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from mars_flow.backbone import freeze, load_station_gru
from mars_flow.data import (
    load_prepared_data,
    make_loaders,
    training_observation_stop,
)
from mars_flow.features import (
    backbone_residual_reliability,
    build_context_features,
    build_od_prior,
    build_station_features,
)
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.trainer import TrainingConfig, evaluate, fit
from mars_flow.utils import (
    load_config,
    resolve_path,
    save_json,
    select_device,
    set_seed,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the base MARS-Flow head with the static residual profile "
            "estimated on a chronologically restricted half of the training "
            "windows (first or second), leaving every other component of the "
            "protocol unchanged."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/mars_flow.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--half", type=str, required=True, choices=["first", "second"])
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    set_seed(int(args.seed if args.seed is not None else config.get("seed", 1)))
    device = select_device(str(config.get("device", "auto")))

    data_config = config["data"]
    model_settings = config["model"]
    training_settings = config["training"]
    history_steps = int(model_settings["history_steps"])
    horizon_steps = int(model_settings["horizon_steps"])
    head_batch_size = int(
        training_settings.get("batch_size", data_config["batch_size"])
    )

    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )

    backbone_path = resolve_path(repository_root, args.backbone_checkpoint)
    raw_checkpoint = torch.load(backbone_path, map_location="cpu")
    checkpoint_type = raw_checkpoint.get("type")
    if checkpoint_type == "agcrn":
        from mars_flow.agcrn_backbone import load_agcrn

        backbone, backbone_metadata = load_agcrn(backbone_path, device=device)
    elif checkpoint_type == "staeformer":
        from mars_flow.staeformer_backbone import load_staeformer

        backbone, backbone_metadata = load_staeformer(backbone_path, device=device)
    else:
        backbone, backbone_metadata = load_station_gru(backbone_path, device=device)
    del raw_checkpoint
    if backbone.config.num_stations != data.values.shape[1]:
        raise ValueError("backbone station count does not match the prepared data")
    freeze(backbone)
    needs_origins = bool(getattr(backbone, "requires_origins", False))

    train_loader, _, _, split_slices = make_loaders(
        data.values,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        batch_size=head_batch_size,
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        return_index=needs_origins,
    )

    training_stop = training_observation_stop(
        split_slices[0],
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        observation_count=len(data.values),
    )
    allowed_time_keys = {
        (int(date), int(slot))
        for date, slot in data.time_keys[:training_stop].tolist()
    }
    od_path = resolve_path(repository_root, data_config["od_path"])
    od_cache_path = (
        repository_root
        / "outputs"
        / f"cache_od_prior_{Path(str(data_config['prepared_path'])).stem}.npz"
    )
    od_prior = None
    if od_path.exists():
        cached = None
        if od_cache_path.exists():
            with np.load(od_cache_path, allow_pickle=False) as payload:
                if int(payload["training_stop"]) == int(training_stop):
                    cached = np.asarray(payload["od_prior"], dtype=np.float32)
        if cached is not None:
            od_prior = cached
        else:
            od_prior = build_od_prior(
                od_path,
                data.station_ids,
                allowed_time_keys=allowed_time_keys,
            )
            od_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                od_cache_path,
                od_prior=od_prior,
                training_stop=np.int64(training_stop),
            )
    station_features = build_station_features(
        data.values,
        od_prior,
        training_stop=training_stop,
    )

    train_subset = train_loader.dataset
    train_indices = list(train_subset.indices)
    midpoint = len(train_indices) // 2
    if args.half == "first":
        selected_indices = train_indices[:midpoint]
    else:
        selected_indices = train_indices[midpoint:]
    profile_loader = DataLoader(
        Subset(train_subset.dataset, selected_indices),
        batch_size=head_batch_size,
        shuffle=False,
        num_workers=int(data_config.get("num_workers", 0)),
    )
    reliability = backbone_residual_reliability(
        backbone,
        profile_loader,
        device,
        horizon_steps=horizon_steps,
        num_stations=data.values.shape[1],
    )

    context_features = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        reliability=reliability,
    )
    train_loader, validation_loader, test_loader, _ = make_loaders(
        data.values,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        batch_size=head_batch_size,
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context_features,
        return_index=needs_origins,
    )

    model_config = MARSFlowConfig(
        num_stations=data.values.shape[1],
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        input_dim=data.values.shape[-1],
        hidden_dim=int(model_settings["hidden_dim"]),
        station_feature_dim=station_features.shape[-1],
        context_feature_dim=context_features.shape[-1],
        residual_bound=float(model_settings["residual_bound"]),
        correction_mode=str(model_settings["correction_mode"]),
        bound_scope=str(model_settings.get("bound_scope", "global")),
        bound_envelope=float(model_settings.get("bound_envelope", 2.0)),
        history_encoder_type=str(model_settings.get("history_encoder_type", "mlp")),
        neighbor_k=int(model_settings.get("neighbor_k", 0)),
    )
    model = MARSFlow(
        model_config,
        backbone=backbone,
        station_features=station_features,
    ).to(device)
    training_config = TrainingConfig(
        residual_pretrain_epochs=int(training_settings["residual_pretrain_epochs"]),
        epochs=int(training_settings["epochs"]),
        learning_rate=float(training_settings["learning_rate"]),
        weight_decay=float(training_settings["weight_decay"]),
        gradient_clip=float(training_settings["gradient_clip"]),
        patience=int(training_settings.get("patience", 10)),
    )
    summary = fit(
        model,
        train_loader,
        validation_loader,
        config=training_config,
        device=device,
    )
    summary["test_metrics"] = evaluate(model, test_loader, device)
    summary["backbone_metadata"] = backbone_metadata
    summary["model_config"] = asdict(model_config)
    summary["variant"] = "base"
    summary["profile_scope"] = f"{args.half}-half"
    summary["profile_window_count"] = len(selected_indices)

    checkpoint_path = resolve_path(repository_root, args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model_config),
            "model_state": model.state_dict(),
            "backbone_config": asdict(backbone.config),
            "backbone_state": backbone.state_dict(),
            "station_features": torch.from_numpy(station_features),
            "reliability": {
                name: torch.from_numpy(values)
                for name, values in reliability.items()
            },
            "summary": summary,
        },
        checkpoint_path,
    )
    metrics_path = resolve_path(repository_root, args.metrics)
    save_json(metrics_path, summary)
    print(f"saved MARS-Flow checkpoint to {checkpoint_path}")
    return summary


if __name__ == "__main__":
    main()
