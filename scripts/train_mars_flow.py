from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset

from mars_flow.backbone import build_backbone, freeze, load_station_gru
from mars_flow.crossfit import (
    PROFILE_PROTOCOL,
    apply_crossfit_profiles,
    checkpoint_evaluation_reliability,
    make_crossfit_folds,
    profile_metadata,
)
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
    # True no-OD ablation: zero the static OD buffer before context construction.
    "no_od": {"zero_od": True},
    "temporal_only": {"context_keep": (0, 5)},
    "static_only": {"context_keep": (5, 9)},
    "temporal_static": {"context_keep": (0, 9)},
    # Bound relaxation: an order-of-magnitude looser cap.
    "loose_bound": {"residual_bound": 50.0},
    # Independent reviewer arm: only residual profiles/head contexts cross-fit.
    "crossfit_profile": {},
}


def apply_context_keep(context_features: np.ndarray, keep: object) -> np.ndarray:
    """Zero every context channel outside the ``keep`` slice (None = drop all)."""
    mask = np.zeros(context_features.shape[-1], dtype=np.float32)
    if keep is not None:
        start, stop = keep  # type: ignore[misc]
        mask[int(start) : int(stop)] = 1.0
    return (context_features * mask).astype(np.float32)


def zero_od_station_features(station_features: np.ndarray) -> np.ndarray:
    """Return a copy with only the three static OD channels removed."""
    if station_features.ndim != 2 or station_features.shape[1] < 7:
        raise ValueError("station_features must have shape [stations, >=7]")
    zeroed = np.array(station_features, dtype=np.float32, copy=True)
    zeroed[:, 4:7] = 0.0
    return zeroed


def _context_keep_signature(keep: object) -> object:
    if keep is None or keep == "keep_all_sentinel":
        return keep
    start, stop = keep  # type: ignore[misc]
    return int(start), int(stop)


def apply_checkpoint_context_keep(
    context_features: np.ndarray,
    checkpoint: dict,
    *,
    variant_override: str | None = None,
) -> np.ndarray:
    """Restore recorded context masking with an explicit legacy-base override."""
    summary = checkpoint.get("summary", {})
    if not isinstance(summary, dict):
        raise ValueError("checkpoint summary must be a mapping")
    recorded_variant = summary.get("variant")
    if recorded_variant is not None and recorded_variant not in VARIANTS:
        raise ValueError(
            f"checkpoint summary has unknown variant {recorded_variant!r}"
        )
    if variant_override is not None and variant_override not in VARIANTS:
        raise ValueError(
            f"unknown variant override {variant_override!r}; "
            f"choose from {sorted(VARIANTS)}"
        )

    has_recorded_keep = "context_keep" in summary
    if has_recorded_keep and recorded_variant is not None:
        variant_keep = VARIANTS[recorded_variant].get(
            "context_keep", "keep_all_sentinel"
        )
        if _context_keep_signature(variant_keep) != _context_keep_signature(
            summary["context_keep"]
        ):
            raise ValueError(
                "checkpoint metadata is contradictory: variant "
                f"{recorded_variant} implies context_keep {variant_keep!r}, "
                f"but summary records {summary['context_keep']!r}"
            )
    has_metadata = has_recorded_keep or recorded_variant is not None
    keep = None
    if has_recorded_keep:
        keep = summary["context_keep"]
    elif recorded_variant is not None:
        keep = VARIANTS[recorded_variant].get(
            "context_keep", "keep_all_sentinel"
        )

    if variant_override is not None:
        override_keep = VARIANTS[variant_override].get(
            "context_keep", "keep_all_sentinel"
        )
        if (
            recorded_variant is not None
            and recorded_variant != variant_override
        ):
            raise ValueError(
                f"--variant {variant_override} conflicts with checkpoint "
                f"summary variant {recorded_variant}"
            )
        if has_recorded_keep and (
            _context_keep_signature(keep)
            != _context_keep_signature(override_keep)
        ):
            raise ValueError(
                f"--variant {variant_override} conflicts with checkpoint "
                f"summary context_keep {keep!r}"
            )
        if not has_metadata:
            keep = override_keep
    elif not has_metadata:
        raise ValueError(
            "checkpoint does not record variant/context_keep; for a legacy "
            "full-context base checkpoint, pass --variant base explicitly"
        )

    if keep == "keep_all_sentinel":
        return context_features
    return apply_context_keep(context_features, keep)


def atomic_torch_save(payload: dict, path: Path) -> None:
    """Write a checkpoint beside its destination and atomically replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_finite_json(payload: object, path: str = "$") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_finite_json(value, f"{path}.{key}")
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _assert_finite_json(value, f"{path}[{index}]")
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise ValueError(f"non-finite JSON number at {path}")


def validate_head_artifacts(
    checkpoint_path: Path,
    metrics_path: Path,
    *,
    seed: int,
    variant: str,
    residual_bound: float,
    hidden_dim: int,
    learning_rate: float,
    validation_only: bool,
    backbone_checkpoint_path: Path | None = None,
    allow_legacy_base: bool = False,
) -> dict[str, str]:
    """Validate complete, mutually consistent and reloadable head artifacts."""
    with metrics_path.open(encoding="utf-8") as handle:
        metrics = json.load(handle)
    if not isinstance(metrics, dict):
        raise ValueError("head metrics must be a JSON object")
    _assert_finite_json(metrics)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    required = {
        "model_config", "model_state", "backbone_config", "backbone_state",
        "station_features", "reliability", "summary",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"checkpoint is missing keys: {sorted(missing)}")
    summary = checkpoint["summary"]
    normalized_summary = json.loads(json.dumps(summary, sort_keys=True))
    if normalized_summary != metrics:
        raise ValueError("checkpoint summary and metrics JSON differ")
    for key in ("history", "best_validation_metrics", "training_config", "model_config"):
        if key not in metrics:
            raise ValueError(f"metrics missing {key}")
    if metrics.get("validation_only", False) != validation_only:
        raise ValueError("validation_only flag mismatch")
    if validation_only:
        def reject_test(payload: object, path: str = "$") -> None:
            if isinstance(payload, dict):
                for key, value in payload.items():
                    if "test" in str(key).lower():
                        raise ValueError(f"validation-only test field at {path}.{key}")
                    reject_test(value, f"{path}.{key}")
            elif isinstance(payload, list):
                for index, value in enumerate(payload):
                    reject_test(value, f"{path}[{index}]")
        reject_test(metrics)
    elif "test_metrics" not in metrics:
        raise ValueError("normal head metrics missing test_metrics")
    model_config_dict = checkpoint["model_config"]
    if metrics["model_config"] != model_config_dict:
        raise ValueError("metrics and checkpoint model_config differ")
    recorded_variant = summary.get("variant")
    legacy_base = allow_legacy_base and variant == "base" and recorded_variant is None
    if recorded_variant != variant and not legacy_base:
        raise ValueError("head variant mismatch")
    if int(model_config_dict["hidden_dim"]) != hidden_dim:
        raise ValueError("head hidden_dim mismatch")
    if float(model_config_dict["residual_bound"]) != float(residual_bound):
        raise ValueError("head residual_bound mismatch")
    if float(metrics["training_config"]["learning_rate"]) != float(learning_rate):
        raise ValueError("head learning_rate mismatch")
    recorded_seed = summary.get("backbone_metadata", {}).get("seed")
    if recorded_seed is not None and int(recorded_seed) != seed:
        raise ValueError("backbone seed mismatch")
    if backbone_checkpoint_path is not None:
        raw_backbone = torch.load(backbone_checkpoint_path, map_location="cpu")
        if raw_backbone.get("config") != checkpoint["backbone_config"]:
            raise ValueError("frozen backbone config does not match its input checkpoint")
        expected_state = raw_backbone.get("model_state")
        actual_state = checkpoint["backbone_state"]
        if not isinstance(expected_state, dict) or set(expected_state) != set(actual_state):
            raise ValueError("frozen backbone state keys do not match its input checkpoint")
        for name, expected_value in expected_state.items():
            if not torch.equal(actual_state[name], expected_value):
                raise ValueError(f"frozen backbone state mismatch at {name}")
    elif recorded_seed is None:
        raise ValueError("backbone seed is unrecorded; input checkpoint identity is required")
    if variant == "no_od":
        if summary.get("zero_od") is not True:
            raise ValueError("no_od summary missing zero_od=true")
        if torch.count_nonzero(checkpoint["station_features"][:, 4:7]) != 0:
            raise ValueError("no_od checkpoint contains nonzero static OD")
    model_config = MARSFlowConfig(**model_config_dict)
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"],
        torch.device("cpu"),
    )
    model = MARSFlow(
        model_config, backbone, checkpoint["station_features"].numpy()
    )
    model.load_state_dict(checkpoint["model_state"])
    if variant == "crossfit_profile":
        if checkpoint.get("profile_metadata") != summary.get("profile_metadata"):
            raise ValueError("crossfit checkpoint and summary profile metadata differ")
        if summary.get("profile_protocol") != PROFILE_PROTOCOL:
            raise ValueError("crossfit summary has the wrong profile_protocol")
        checkpoint_evaluation_reliability(checkpoint)
    return {
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "metrics_sha256": _file_sha256(metrics_path),
    }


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
    parser.add_argument(
        "--od-cache",
        type=Path,
        default=None,
        help="OD-prior cache destination; an existing legacy cache is read-only "
        "and reused before a new cache is written here",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="fit and save validation artifacts without evaluating or recording test metrics",
    )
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
    legacy_od_cache_path = (
        repository_root
        / "outputs"
        / f"cache_od_prior_{Path(str(data_config['prepared_path'])).stem}.npz"
    )
    od_cache_path = (
        resolve_path(repository_root, args.od_cache)
        if args.od_cache is not None
        else legacy_od_cache_path
    )
    od_prior = None
    if od_path.exists():
        cached = None
        # Never rewrite an existing cache. An explicit Round-1 destination may
        # reuse the legacy cache read-only, and is written only on a cache miss.
        cache_candidates = [od_cache_path]
        if od_cache_path != legacy_od_cache_path:
            cache_candidates.append(legacy_od_cache_path)
        for cache_path in cache_candidates:
            if not cache_path.exists():
                continue
            with np.load(cache_path, allow_pickle=False) as payload:
                if int(payload["training_stop"]) == int(training_stop):
                    cached = np.asarray(payload["od_prior"], dtype=np.float32)
                    break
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
    variant = str(args.variant)
    overrides = VARIANTS[variant]
    zero_od = bool(overrides.get("zero_od", False))
    if zero_od:
        station_features = zero_od_station_features(station_features)
    reliability = backbone_residual_reliability(
        backbone,
        train_loader,
        device,
        horizon_steps=horizon_steps,
        num_stations=data.values.shape[1],
    )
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
    crossfit_metadata = None
    fold_reliability = None
    if variant == "crossfit_profile":
        folds = make_crossfit_folds(
            len(train_loader.dataset),
            history_steps=history_steps,
            horizon_steps=horizon_steps,
        )
        fold_reliability = {}
        for fold_name, fold in folds.items():
            profile_loader = DataLoader(
                Subset(train_loader.dataset, fold.profile_origins.tolist()),
                batch_size=int(train_loader.batch_size or head_batch_size),
                shuffle=False,
                num_workers=int(data_config.get("num_workers", 0)),
            )
            # The exact existing estimator is reused; only its origins differ.
            fold_reliability[fold_name] = backbone_residual_reliability(
                backbone,
                profile_loader,
                device,
                horizon_steps=horizon_steps,
                num_stations=data.values.shape[1],
            )
        apply_crossfit_profiles(
            context_features,
            folds=folds,
            fold_reliability=fold_reliability,
        )
        crossfit_metadata = profile_metadata(
            folds=folds,
            history_steps=history_steps,
            horizon_steps=horizon_steps,
            full_reliability=reliability,
            fold_reliability=fold_reliability,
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
    summary["timing"] = {
        "train_seconds": train_seconds,
        "epochs_ran": len(summary.get("history", [])),
    }
    if args.validation_only:
        # Frozen-backbone metadata historically contains test_metrics. Do not
        # carry those fields into a validation-selection artifact.
        summary["backbone_metadata"] = {
            key: value
            for key, value in backbone_metadata.items()
            if "test" not in key.lower()
        }
        summary["validation_only"] = True
    else:
        inference_start = time.perf_counter()
        summary["test_metrics"] = evaluate(model, test_loader, device)
        summary["timing"]["inference_seconds"] = (
            time.perf_counter() - inference_start
        )
        summary["backbone_metadata"] = backbone_metadata
    summary["model_config"] = asdict(model_config)
    summary["variant"] = variant
    summary["zero_od"] = zero_od
    summary["context_keep"] = overrides.get(
        "context_keep", "keep_all_sentinel"
    )
    if crossfit_metadata is not None:
        summary["profile_protocol"] = PROFILE_PROTOCOL
        summary["profile_metadata"] = crossfit_metadata

    checkpoint_path = resolve_path(
        repository_root,
        args.checkpoint
        if args.checkpoint is not None
        else training_settings["checkpoint"],
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "model_config": asdict(model_config),
        "model_state": model.state_dict(),
        "backbone_config": asdict(backbone.config),
        "backbone_state": backbone.state_dict(),
        "station_features": torch.from_numpy(station_features),
        # This is always the deployment-available full-training profile.
        "reliability": {
            name: torch.from_numpy(values)
            for name, values in reliability.items()
        },
        "summary": summary,
    }
    if crossfit_metadata is not None and fold_reliability is not None:
        checkpoint_payload.update({
            "profile_protocol": PROFILE_PROTOCOL,
            "profile_metadata": crossfit_metadata,
            "fold_reliability": {
                fold_name: {
                    name: torch.from_numpy(values)
                    for name, values in profile.items()
                }
                for fold_name, profile in fold_reliability.items()
            },
        })
    atomic_torch_save(checkpoint_payload, checkpoint_path)
    metrics_path = resolve_path(
        repository_root,
        args.metrics if args.metrics is not None else training_settings["metrics"],
    )
    save_json(metrics_path, summary)
    print(f"saved MARS-Flow checkpoint to {checkpoint_path}")
    return summary


if __name__ == "__main__":
    main()
