from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np

from mars_flow.backbone import freeze, load_station_gru
from mars_flow.data import (
    load_prepared_data,
    make_loaders,
    training_observation_stop,
)
from mars_flow.features import (
    backbone_residual_neighbor_weights,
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


VARIANTS: dict[str, dict[str, object]] = {
    "base": {},
    "spatial": {"neighbor_k": 8},
    "station_bound": {"bound_scope": "station"},
    "horizon_bound": {"bound_scope": "horizon"},
    "gru_encoder": {"history_encoder_type": "gru"},
    "spatial_station_bound": {"neighbor_k": 8, "bound_scope": "station"},
    "station_horizon_bound": {"bound_scope": "station_horizon"},
    # Component ablation: keep only the named channel group of the
    # 16-channel context bank (0:5 temporal, 5:9 residual profile,
    # 9:12 OD aggregates, 12:16 availability flags).
    "no_context": {"context_keep": None},
    "temporal_only": {"context_keep": (0, 5)},
    "static_only": {"context_keep": (5, 9)},
    "temporal_static": {"context_keep": (0, 9)},
    # Bound relaxation: an order-of-magnitude looser cap.
    "loose_bound": {"residual_bound": 50.0},
}


def apply_context_keep(context_features: np.ndarray, keep: object) -> np.ndarray:
    """Zero every context channel outside the ``keep`` slice (None = drop all)."""
    mask = np.zeros(context_features.shape[-1], dtype=np.float32)
    if keep is not None:
        start, stop = keep  # type: ignore[misc]
        mask[int(start) : int(stop)] = 1.0
    return (context_features * mask).astype(np.float32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train MARS-Flow on top of a frozen station-flow backbone."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mars_flow.yaml"),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--variant",
        type=str,
        default="base",
        choices=sorted(VARIANTS),
        help="head variant preset applied on top of the config file",
    )
    parser.add_argument("--backbone-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    # Hyperparameter overrides for the validation-selection grid.
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--residual-bound", type=float, default=None)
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
    backbone_settings = config["backbone"]
    history_steps = int(model_settings["history_steps"])
    horizon_steps = int(model_settings["horizon_steps"])
    head_batch_size = int(
        training_settings.get("batch_size", data_config["batch_size"])
    )

    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )

    backbone_path = resolve_path(
        repository_root,
        args.backbone_checkpoint
        if args.backbone_checkpoint is not None
        else backbone_settings["checkpoint"],
    )
    raw_checkpoint = torch.load(backbone_path, map_location="cpu")
    checkpoint_type = raw_checkpoint.get("type")
    if checkpoint_type == "agcrn":
        from mars_flow.agcrn_backbone import load_agcrn

        backbone, backbone_metadata = load_agcrn(backbone_path, device=device)
    elif checkpoint_type == "staeformer":
        from mars_flow.staeformer_backbone import load_staeformer

        backbone, backbone_metadata = load_staeformer(backbone_path, device=device)
    elif checkpoint_type == "gwnet":
        from mars_flow.gwnet_backbone import load_gwnet

        backbone, backbone_metadata = load_gwnet(backbone_path, device=device)
    elif checkpoint_type == "mtgnn":
        from mars_flow.mtgnn_backbone import load_mtgnn

        backbone, backbone_metadata = load_mtgnn(backbone_path, device=device)
    elif checkpoint_type == "stgcn":
        from mars_flow.stgcn_backbone import load_stgcn

        backbone, backbone_metadata = load_stgcn(backbone_path, device=device)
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
    reliability = backbone_residual_reliability(
        backbone,
        train_loader,
        device,
        horizon_steps=horizon_steps,
        num_stations=data.values.shape[1],
    )
    variant = str(args.variant)
    overrides = VARIANTS[variant]
    bound_scope = str(
        overrides.get("bound_scope", model_settings.get("bound_scope", "global"))
    )
    bound_envelope = float(
        overrides.get(
            "bound_envelope",
            model_settings.get("bound_envelope", 2.0),
        )
    )
    history_encoder_type = str(
        overrides.get(
            "history_encoder_type",
            model_settings.get("history_encoder_type", "mlp"),
        )
    )
    neighbor_k = int(
        overrides.get("neighbor_k", model_settings.get("neighbor_k", 0))
    )
    neighbor_weights = None
    if neighbor_k > 0:
        neighbor_weights = backbone_residual_neighbor_weights(
            backbone,
            train_loader,
            device,
            num_stations=data.values.shape[1],
            top_k=neighbor_k,
        )
    context_features = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        reliability=reliability,
    )
    if "context_keep" in overrides:
        context_features = apply_context_keep(
            context_features, overrides["context_keep"]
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
        hidden_dim=int(
            args.hidden_dim
            if args.hidden_dim is not None
            else model_settings["hidden_dim"]
        ),
        station_feature_dim=station_features.shape[-1],
        context_feature_dim=context_features.shape[-1],
        residual_bound=float(
            args.residual_bound
            if args.residual_bound is not None
            else overrides.get("residual_bound", model_settings["residual_bound"])
        ),
        correction_mode=str(model_settings["correction_mode"]),
        bound_scope=bound_scope,
        bound_envelope=bound_envelope,
        history_encoder_type=history_encoder_type,
        neighbor_k=neighbor_k,
    )
    model = MARSFlow(
        model_config,
        backbone=backbone,
        station_features=station_features,
    ).to(device)
    if neighbor_weights is not None:
        model.set_neighbor_weights(neighbor_weights)
    training_config = TrainingConfig(
        residual_pretrain_epochs=int(training_settings["residual_pretrain_epochs"]),
        epochs=int(training_settings["epochs"]),
        learning_rate=float(
            args.learning_rate
            if args.learning_rate is not None
            else training_settings["learning_rate"]
        ),
        weight_decay=float(training_settings["weight_decay"]),
        gradient_clip=float(training_settings["gradient_clip"]),
        patience=int(training_settings.get("patience", 10)),
    )
    train_start = time.perf_counter()
    summary = fit(
        model,
        train_loader,
        validation_loader,
        config=training_config,
        device=device,
    )
    train_seconds = time.perf_counter() - train_start
    inference_start = time.perf_counter()
    summary["test_metrics"] = evaluate(model, test_loader, device)
    inference_seconds = time.perf_counter() - inference_start
    summary["timing"] = {
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
        "epochs_ran": len(summary.get("history", [])),
    }
    summary["backbone_metadata"] = backbone_metadata
    summary["model_config"] = asdict(model_config)
    summary["variant"] = variant

    checkpoint_path = resolve_path(
        repository_root,
        args.checkpoint
        if args.checkpoint is not None
        else training_settings["checkpoint"],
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
    metrics_path = resolve_path(
        repository_root,
        args.metrics if args.metrics is not None else training_settings["metrics"],
    )
    save_json(metrics_path, summary)
    print(f"saved MARS-Flow checkpoint to {checkpoint_path}")
    return summary


if __name__ == "__main__":
    main()
