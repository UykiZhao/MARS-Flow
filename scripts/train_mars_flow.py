from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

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
        description="Train MARS-Flow on top of a frozen station-flow backbone."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mars_flow.yaml"),
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    set_seed(int(config.get("seed", 1)))
    device = select_device(str(config.get("device", "auto")))

    data_config = config["data"]
    model_settings = config["model"]
    training_settings = config["training"]
    backbone_settings = config["backbone"]
    history_steps = int(model_settings["history_steps"])
    horizon_steps = int(model_settings["horizon_steps"])

    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    train_loader, _, _, split_slices = make_loaders(
        data.values,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
    )

    backbone_path = resolve_path(repository_root, backbone_settings["checkpoint"])
    backbone, backbone_metadata = load_station_gru(backbone_path, device=device)
    if backbone.config.num_stations != data.values.shape[1]:
        raise ValueError("backbone station count does not match the prepared data")
    freeze(backbone)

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
    od_prior = (
        build_od_prior(
            od_path,
            data.station_ids,
            allowed_time_keys=allowed_time_keys,
        )
        if od_path.exists()
        else None
    )
    station_features = build_station_features(
        data.values,
        od_prior,
        training_stop=training_stop,
    )
    reliability = backbone_residual_reliability(
        backbone,
        train_loader,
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
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context_features,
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

    checkpoint_path = resolve_path(
        repository_root,
        training_settings["checkpoint"],
    )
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
    metrics_path = resolve_path(repository_root, training_settings["metrics"])
    save_json(metrics_path, summary)
    print(f"saved MARS-Flow checkpoint to {checkpoint_path}")
    return summary


if __name__ == "__main__":
    main()
