"""Two-fold cross-fitting for residual profiles, not for backbone training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import torch


PROFILE_PROTOCOL = "crossfit_v1"
PROFILE_CHANNEL_SLICE = slice(5, 9)


@dataclass(frozen=True)
class CrossfitFold:
    """One head-fit fold and its purged, complementary profile source."""

    name: str
    fit_origins: np.ndarray
    profile_origins: np.ndarray
    profile_source_fold: str


def indices_sha256(indices: np.ndarray) -> str:
    values = np.ascontiguousarray(indices, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def reliability_sha256(reliability: dict[str, np.ndarray]) -> dict[str, str]:
    expected = {"absolute_mean", "signed_mean"}
    if set(reliability) != expected:
        raise ValueError(f"reliability keys must be {sorted(expected)}")
    return {
        name: hashlib.sha256(
            np.ascontiguousarray(values, dtype=np.float32).tobytes()
        ).hexdigest()
        for name, values in reliability.items()
    }


def make_crossfit_folds(
    train_window_count: int,
    *,
    history_steps: int,
    horizon_steps: int,
) -> dict[str, CrossfitFold]:
    """Partition head-fit origins and purge both complementary profile sources.

    A and B are consecutive halves of the available training origins. Profile A
    (used to fit B) ends before B's first history; profile B (used to fit A)
    starts after A's last target. Thus neither profile shares an observation
    with the head-fit windows that consume it.
    """

    count = int(train_window_count)
    history = int(history_steps)
    horizon = int(horizon_steps)
    if history < 1 or horizon < 1:
        raise ValueError("history_steps and horizon_steps must be positive")
    split = count // 2
    purge = history + horizon - 1
    fit_a = np.arange(0, split, dtype=np.int64)
    fit_b = np.arange(split, count, dtype=np.int64)
    profile_a = np.arange(0, max(0, split - purge), dtype=np.int64)
    profile_b = np.arange(min(count, split + purge), count, dtype=np.int64)
    if not len(fit_a) or not len(fit_b) or not len(profile_a) or not len(profile_b):
        raise ValueError(
            "training split is too short for two non-empty cross-fit profiles "
            f"after purging {purge} boundary origins"
        )
    folds = {
        "A": CrossfitFold("A", fit_a, profile_a, "B"),
        "B": CrossfitFold("B", fit_b, profile_b, "A"),
    }
    # Complete observation disjointness, including histories as well as targets.
    for fold in folds.values():
        fit = fold.fit_origins
        source = folds[fold.profile_source_fold].profile_origins
        if fold.name == "A":
            assert int(source.min()) > int(fit.max()) + purge
        else:
            assert int(source.max()) + purge < int(fit.min())
    return folds


def apply_crossfit_profiles(
    context_features: np.ndarray,
    *,
    folds: dict[str, CrossfitFold],
    fold_reliability: dict[str, dict[str, np.ndarray]],
) -> np.ndarray:
    """Replace only training context 5:9 with the complementary-fold profile.

    The input is updated in place to avoid duplicating the full data context.
    Origins outside both fit folds (validation/test) retain the full-train
    profile with which ``context_features`` was constructed.
    """

    if context_features.ndim != 4 or context_features.shape[-1] < 9:
        raise ValueError("context_features must have shape [windows, H, N, >=9]")
    if set(folds) != {"A", "B"} or set(fold_reliability) != {"A", "B"}:
        raise ValueError("exactly folds A/B and fold profiles A/B are required")
    assigned = np.zeros(len(context_features), dtype=bool)
    for fold in folds.values():
        source = fold_reliability[fold.profile_source_fold]
        absolute = np.asarray(source["absolute_mean"], dtype=np.float32)
        signed = np.asarray(source["signed_mean"], dtype=np.float32)
        expected = context_features.shape[1:3] + (2,)
        if absolute.shape != expected or signed.shape != expected:
            raise ValueError(
                f"fold reliability must have shape {expected}, got "
                f"{absolute.shape} and {signed.shape}"
            )
        if not np.isfinite(absolute).all() or not np.isfinite(signed).all():
            raise ValueError("fold reliability contains non-finite values")
        origins = fold.fit_origins
        if len(origins) == 0 or int(origins.min()) < 0 or int(origins.max()) >= len(context_features):
            raise ValueError(f"fold {fold.name} fit origins are out of range")
        if assigned[origins].any():
            raise ValueError("cross-fit head-training origins must be disjoint")
        assigned[origins] = True
        context_features[origins, :, :, 5:7] = absolute[None, ...]
        context_features[origins, :, :, 7:9] = signed[None, ...]
    return context_features


def profile_metadata(
    *,
    folds: dict[str, CrossfitFold],
    history_steps: int,
    horizon_steps: int,
    full_reliability: dict[str, np.ndarray],
    fold_reliability: dict[str, dict[str, np.ndarray]],
) -> dict[str, object]:
    """Create JSON-safe source, hash, and deployment-profile provenance."""

    purge = int(history_steps) + int(horizon_steps) - 1
    fold_rows: dict[str, object] = {}
    for name, fold in folds.items():
        source_name = fold.profile_source_fold
        source = folds[source_name].profile_origins
        fold_rows[name] = {
            "fit_origins": {
                "start": int(fold.fit_origins[0]),
                "stop_exclusive": int(fold.fit_origins[-1]) + 1,
                "count": int(len(fold.fit_origins)),
                "sha256": indices_sha256(fold.fit_origins),
            },
            "profile_source_fold": source_name,
            "profile_source_origins": {
                "start": int(source[0]),
                "stop_exclusive": int(source[-1]) + 1,
                "count": int(len(source)),
                "sha256": indices_sha256(source),
            },
            "profile_sha256": reliability_sha256(fold_reliability[source_name]),
        }
    full_count = int(sum(len(fold.fit_origins) for fold in folds.values()))
    full_indices = np.arange(full_count, dtype=np.int64)
    return {
        "profile_protocol": PROFILE_PROTOCOL,
        "fold_count": 2,
        "fold_split": "consecutive_half_train_forecast_origins",
        "boundary_purge_origins": purge,
        "purge_rule": "history_steps + horizon_steps - 1",
        "history_steps": int(history_steps),
        "horizon_steps": int(horizon_steps),
        "folds": fold_rows,
        "full_train_profile": {
            "source": "all_available_training_forecast_origins",
            "origin_count": full_count,
            "origins_sha256": indices_sha256(full_indices),
            "profile_sha256": reliability_sha256(full_reliability),
            "deployment_available": True,
        },
        "training_profile": "complementary_purged_fold_by_origin",
        "validation_profile": "full_train_profile",
        "test_profile": "full_train_profile",
        "backbone_crossfitted": False,
        "folds_are_not_training_seeds": True,
        "limitation": (
            "The frozen backbone was already trained under the original "
            "full-training protocol; only residual profiles and the head "
            "training context are cross-fitted."
        ),
    }


def validate_checkpoint_tensors(checkpoint: dict) -> None:
    """Recursively reject missing, non-numeric, bool, and non-finite state."""
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a mapping")

    def walk(value: object, path: str, *, tensor_leaves: bool = False) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, f"{path}.{key}", tensor_leaves=tensor_leaves)
            return
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]", tensor_leaves=tensor_leaves)
            return
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bool or not (
                value.dtype.is_floating_point or value.dtype.is_complex
                or value.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            ):
                raise ValueError(f"checkpoint tensor {path} is bool or non-numeric")
            if (value.dtype.is_floating_point or value.dtype.is_complex) and not bool(torch.isfinite(value).all()):
                raise ValueError(f"checkpoint tensor {path} contains NaN/Inf")
            return
        if isinstance(value, np.ndarray):
            if value.dtype.kind == "b" or value.dtype.kind not in "iufc":
                raise ValueError(f"checkpoint array {path} is bool or non-numeric")
            if value.dtype.kind in "fc" and not np.isfinite(value).all():
                raise ValueError(f"checkpoint array {path} contains NaN/Inf")
            return
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError(f"checkpoint numeric value {path} contains NaN/Inf")
        if tensor_leaves:
            raise ValueError(f"checkpoint state leaf {path} is missing, bool, or non-numeric")

    for key in ("model_state", "backbone_state", "reliability", "fold_reliability"):
        if key not in checkpoint or not isinstance(checkpoint[key], dict) or not checkpoint[key]:
            raise ValueError(f"checkpoint is missing non-empty {key}")
        walk(checkpoint[key], key, tensor_leaves=True)
    if "station_features" not in checkpoint:
        raise ValueError("checkpoint is missing station_features")
    walk(checkpoint["station_features"], "station_features", tensor_leaves=True)
    walk(checkpoint, "checkpoint")
    for name in ("absolute_mean", "signed_mean"):
        if name not in checkpoint["reliability"]:
            raise ValueError(f"checkpoint reliability is missing {name}")
    if set(checkpoint["fold_reliability"]) != {"A", "B"}:
        raise ValueError("checkpoint fold_reliability must contain A/B")
    for fold in ("A", "B"):
        if not isinstance(checkpoint["fold_reliability"][fold], dict):
            raise ValueError(f"fold {fold} reliability must be a mapping")
        for name in ("absolute_mean", "signed_mean"):
            if name not in checkpoint["fold_reliability"][fold]:
                raise ValueError(f"fold {fold} reliability is missing {name}")


def validate_checkpoint_internal_consistency(checkpoint: dict) -> None:
    """Bind duplicate model buffers to independent frozen-backbone artifacts."""
    validate_checkpoint_tensors(checkpoint)
    model_state = checkpoint["model_state"]
    backbone_state = checkpoint["backbone_state"]
    station = checkpoint["station_features"]
    if "station_features" not in model_state or not isinstance(model_state["station_features"], torch.Tensor):
        raise ValueError("model_state is missing numeric station_features")
    if not torch.equal(model_state["station_features"], station):
        raise ValueError("model_state station_features differs from checkpoint station_features")
    internal_backbone = {
        name[len("backbone."):]: value
        for name, value in model_state.items() if name.startswith("backbone.")
    }
    if set(internal_backbone) != set(backbone_state):
        raise ValueError("model_state backbone buffers/weights do not match backbone_state keys")
    for name, value in backbone_state.items():
        if not torch.equal(internal_backbone[name], value):
            raise ValueError(f"model_state backbone.{name} differs from independent backbone_state")
    model_config = checkpoint.get("model_config")
    backbone_config = checkpoint.get("backbone_config")
    if not isinstance(model_config, dict) or not isinstance(backbone_config, dict):
        raise ValueError("checkpoint model/backbone config must be mappings")
    for key in ("num_stations", "history_steps", "horizon_steps", "input_dim"):
        if key not in model_config or key not in backbone_config:
            raise ValueError(f"checkpoint config is missing {key}")
        if isinstance(model_config[key], bool) or isinstance(backbone_config[key], bool) or model_config[key] != backbone_config[key]:
            raise ValueError(f"model/backbone config mismatch at {key}")


def checkpoint_evaluation_reliability(checkpoint: dict) -> dict[str, np.ndarray]:
    """Restore deployment context exclusively from full-train reliability."""

    reliability = checkpoint.get("reliability")
    if not isinstance(reliability, dict):
        raise ValueError("checkpoint is missing full-train reliability")
    if checkpoint.get("summary", {}).get("variant") != "crossfit_profile":
        return {
            name: values.detach().cpu().numpy().astype(np.float32)
            for name, values in reliability.items()
        }
    if checkpoint.get("profile_protocol") != PROFILE_PROTOCOL:
        raise ValueError("crossfit checkpoint is missing crossfit_v1 protocol")
    metadata = checkpoint.get("profile_metadata")
    if not isinstance(metadata, dict) or metadata.get("profile_protocol") != PROFILE_PROTOCOL:
        raise ValueError("crossfit checkpoint is missing profile metadata")
    if metadata.get("validation_profile") != "full_train_profile" or metadata.get("test_profile") != "full_train_profile":
        raise ValueError("crossfit validation/test must use the full-train profile")
    restored = {
        name: values.detach().cpu().numpy().astype(np.float32)
        for name, values in reliability.items()
    }
    if any(not np.isfinite(values).all() for values in restored.values()):
        raise ValueError("checkpoint full-train profile contains non-finite values")
    recorded = metadata["full_train_profile"]["profile_sha256"]
    if reliability_sha256(restored) != recorded:
        raise ValueError("checkpoint full-train profile hash mismatch")
    fold_values = checkpoint.get("fold_reliability")
    if not isinstance(fold_values, dict) or set(fold_values) != {"A", "B"}:
        raise ValueError("crossfit checkpoint must retain fold profiles A/B")
    for fold_name, row in metadata["folds"].items():
        source_name = row["profile_source_fold"]
        source_values = {
            key: value.detach().cpu().numpy().astype(np.float32)
            for key, value in fold_values[source_name].items()
        }
        if any(not np.isfinite(values).all() for values in source_values.values()):
            raise ValueError(f"fold {source_name} profile contains non-finite values")
        if reliability_sha256(source_values) != row["profile_sha256"]:
            raise ValueError(f"fold {source_name} profile hash mismatch")
    return restored
