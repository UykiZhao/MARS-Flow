"""Two fair frozen-backbone correction controls for the R4-3 review.

The matched linear control inherits the real MARS-Flow forward pass and
training protocol, replacing only its nonlinear history encoder by a linear
map. The delta-Adapter control is an output-only experimental adaptation of
the published Ada-Y module (reference commit
0add06ea7b4d2e0a84c364a8be72eef2676a92f2); it is not an official packaged
baseline. All new artifacts stay below outputs/round1/.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from mars_flow.backbone import build_backbone, freeze
from mars_flow.data import (
    FlowWindowDataset,
    chronological_splits,
    load_prepared_data,
    make_loaders,
)
from mars_flow.features import build_context_features
from mars_flow.metrics import flow_metrics
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.trainer import TrainingConfig, fit
from mars_flow.utils import (
    load_config,
    save_json,
    select_device,
    set_seed,
)
from scripts.paired_analysis import _hierarchical_bootstrap
from scripts.train_mars_flow import apply_checkpoint_context_keep

REPO = Path(__file__).resolve().parents[1]
ROUND1 = Path("outputs/round1")
ARTIFACT_ROOT = ROUND1 / "fair_correction_controls"
SYSTEM_SEEDS = {
    "shanghai": [1, 2, 3, 4, 5],
    "hangzhou": [1, 2, 3],
}
CONFIGS = {
    "shanghai": Path("configs/agcrn_shanghai.yaml"),
    "hangzhou": Path("configs/agcrn_hangzhou.yaml"),
}
REPORT_PATHS = {
    "matched_linear": ROUND1 / "json/matched_linear_head.json",
    "delta_adapter": ROUND1 / "json/delta_adapter_offline.json",
}
RESIDUAL_BOUND = 7.5
RNG_SEED = 20260916
BOOTSTRAP_REPLICATES = 10000
ADA_Y_REFERENCE_COMMIT = "0add06ea7b4d2e0a84c364a8be72eef2676a92f2"
DELTA_GRID = [
    {"delta": delta, "hidden": hidden, "lr": lr}
    for delta in (0.01, 0.1, 1.0)
    for hidden in (64, 512)
    for lr in (1e-4, 3e-4)
]
ADAPTER_BATCH_SIZE = 32
ADAPTER_MAX_EPOCHS = 10
ADAPTER_PATIENCE = 3


class MatchedLinearHead(MARSFlow):
    """MARS head with an affine history path and the unchanged forward/loss.

    The other linear paths (station, context, horizon and output), the actual
    history/static information, tanh bound and non-negative output clip are
    inherited directly from MARSFlow. Consequently the pre-tanh correction is
    affine in exactly the same history/context/station inputs.
    """

    def __init__(
        self,
        config: MARSFlowConfig,
        backbone: nn.Module,
        station_features: np.ndarray | torch.Tensor,
    ) -> None:
        if config.history_encoder_type != "mlp":
            raise ValueError("matched linear control requires the MARS MLP setup")
        super().__init__(config, backbone, station_features)
        self.history_encoder = nn.Linear(
            config.history_steps * config.input_dim,
            config.hidden_dim,
        )


class DeltaAdapter(nn.Module):
    """Output-only Ada-Y adaptation with the official InstanceNorm1d form."""

    def __init__(
        self,
        *,
        horizon_steps: int,
        num_stations: int,
        hidden: int,
        delta: float,
    ) -> None:
        super().__init__()
        if horizon_steps < 1 or num_stations < 1 or hidden < 1:
            raise ValueError("horizon, stations and hidden must be positive")
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.horizon_steps = int(horizon_steps)
        self.num_stations = int(num_stations)
        self.input_dim = 2
        self.width = self.horizon_steps * self.num_stations * self.input_dim
        self.hidden = int(hidden)
        self.delta = float(delta)
        self.linear1 = nn.Linear(self.width, self.hidden)
        self.relu1 = nn.ReLU()
        self.norm1 = nn.InstanceNorm1d(1)
        self.linear2 = nn.Linear(self.hidden, self.hidden)
        self.relu2 = nn.ReLU()
        self.norm2 = nn.InstanceNorm1d(1)
        self.linear3 = nn.Linear(self.hidden, self.width)

    @staticmethod
    def _instance_norm(module: nn.InstanceNorm1d, value: torch.Tensor) -> torch.Tensor:
        # Official Ada-Y normalizes each flattened hidden vector as [B,1,H].
        return module(value.unsqueeze(1)).squeeze(1)

    def forward(self, raw_backbone: torch.Tensor) -> dict[str, torch.Tensor]:
        if raw_backbone.ndim != 4 or raw_backbone.shape[-1] != 2:
            raise ValueError("raw backbone prediction must have shape [B,H,N,2]")
        batch, horizon, stations, _ = raw_backbone.shape
        if (horizon, stations) != (self.horizon_steps, self.num_stations):
            raise ValueError("raw backbone horizon/station shape mismatch")
        value = raw_backbone.reshape(batch, self.width)
        value = self._instance_norm(self.norm1, self.relu1(self.linear1(value)))
        value = self._instance_norm(self.norm2, self.relu2(self.linear2(value)))
        value = self.linear3(value)
        correction = torch.tanh(value).reshape_as(raw_backbone) * self.delta
        prediction = (raw_backbone + correction).clamp_min(0.0)
        return {"prediction": prediction, "correction": correction}


def detailed_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    """Overall, entry/exit, and per-horizon metrics on native counts."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError("prediction/target must have matching [W,H,N,F] shapes")
    result: dict[str, object] = dict(flow_metrics(prediction, target))
    result["horizon"] = [
        flow_metrics(prediction[:, index], target[:, index])
        for index in range(prediction.shape[1])
    ]
    return result


def window_losses(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    prediction = np.clip(np.asarray(prediction, dtype=np.float64), 0.0, None)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("window losses require matching [W,H,N,F] arrays")
    return np.abs(prediction - target).mean(axis=(1, 2, 3))


def paired_differences(
    control_prediction: np.ndarray,
    reference_prediction: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Reference-minus-control window MAE; positive favors the control."""
    return window_losses(reference_prediction, target) - window_losses(
        control_prediction, target
    )


def paired_summary(
    differences: list[np.ndarray],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    rng: np.random.Generator,
) -> dict[str, object]:
    if not differences or any(not len(values) for values in differences):
        raise ValueError("paired summaries require non-empty runs")
    per_seed = [float(np.mean(values)) for values in differences]
    estimates = _hierarchical_bootstrap(
        differences, replicates=replicates, rng=rng
    )
    return {
        "direction": "reference minus control; positive favors control",
        "per_seed": per_seed,
        "mean": float(np.mean(per_seed)),
        "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
        "ci95": [
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
        ],
        "replicates": int(replicates),
        "rng_seed": RNG_SEED,
        "block_length": max(
            1,
            int(np.ceil(min(len(values) for values in differences) ** (1.0 / 3.0))),
        ),
    }


def run_paths(control: str, system: str, seed: int) -> dict[str, Path]:
    if control not in REPORT_PATHS or system not in SYSTEM_SEEDS:
        raise ValueError("unknown control or system")
    prefix = f"{control}_agcrn_{system}_seed{seed}"
    root = ARTIFACT_ROOT / control
    return {
        "checkpoint": root / "checkpoints" / f"{prefix}.pt",
        "metrics": root / "metrics" / f"{prefix}.json",
        "dump": root / "preds" / f"{prefix}.npz",
    }


def _source_checkpoint_path(system: str, seed: int) -> Path:
    return Path(f"checkpoints/mars_flow_agcrn_{system}_seed{seed}.pt")


def _source_dump_path(system: str, seed: int) -> Path:
    return Path(f"outputs/preds/agcrn_{system}_seed{seed}.npz")


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _load_dump(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        result = {
            name: np.asarray(payload[name])
            for name in ("prediction", "backbone", "correction", "target", "origins")
        }
    shape = result["prediction"].shape
    if len(shape) != 4 or result["origins"].shape != (shape[0],):
        raise ValueError(f"invalid dump shapes: {path}")
    if any(result[name].shape != shape for name in ("backbone", "correction", "target")):
        raise ValueError(f"unaligned dump arrays: {path}")
    return result


def _targets_all(values: np.ndarray, history: int, horizon: int) -> np.ndarray:
    count = len(values) - history - horizon + 1
    return np.stack(
        [values[start + history : start + history + horizon] for start in range(count)]
    ).astype(np.float32)


def _predict_head(
    model: MARSFlow, loader: DataLoader, device: torch.device
) -> dict[str, np.ndarray]:
    model.eval()
    parts: dict[str, list[np.ndarray]] = {
        "prediction": [],
        "backbone": [],
        "correction": [],
        "target": [],
        "origins": [],
    }
    with torch.no_grad():
        for history, target, context, origins in loader:
            output = model(
                history.to(device),
                context.to(device),
                origins=origins.to(device),
            )
            parts["prediction"].append(output["prediction"].cpu().numpy())
            parts["backbone"].append(output["backbone_prediction"].cpu().numpy())
            parts["correction"].append(output["correction"].cpu().numpy())
            parts["target"].append(target.numpy())
            parts["origins"].append(origins.numpy())
    return {name: np.concatenate(values) for name, values in parts.items()}


def run_matched_linear(
    system: str, seed: int, *, device_name: str = "auto"
) -> dict[str, object]:
    """Train one linear head with the original MARS fit function and protocol."""
    started = time.perf_counter()
    set_seed(seed)
    device = select_device(device_name)
    config = load_config(REPO / CONFIGS[system])
    data = load_prepared_data(REPO / config["data"]["prepared_path"])
    source_path = _source_checkpoint_path(system, seed)
    checkpoint = torch.load(REPO / source_path, map_location="cpu")
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    if model_config.residual_bound != RESIDUAL_BOUND:
        raise ValueError("matched control requires the source tau=7.5 bound")
    backbone = freeze(
        build_backbone(
            checkpoint["backbone_config"], checkpoint["backbone_state"], device
        )
    )
    station_features = checkpoint["station_features"].numpy().astype(np.float32)
    reliability = {
        name: value.numpy().astype(np.float32)
        for name, value in checkpoint["reliability"].items()
    }
    context = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        reliability=reliability,
    )
    context = apply_checkpoint_context_keep(
        context, checkpoint, variant_override="base"
    )
    train_loader, validation_loader, test_loader, _ = make_loaders(
        data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        batch_size=int(config["training"].get("batch_size", config["data"]["batch_size"])),
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        num_workers=int(config["data"].get("num_workers", 0)),
        context_features=context,
        return_index=True,
    )
    model = MatchedLinearHead(model_config, backbone, station_features).to(device)
    training_config = TrainingConfig(**checkpoint["summary"]["training_config"])
    train_started = time.perf_counter()
    summary = fit(
        model,
        train_loader,
        validation_loader,
        config=training_config,
        device=device,
    )
    train_seconds = time.perf_counter() - train_started
    dump = _predict_head(model, test_loader, device)
    summary.update({
        "control": "matched_linear",
        "system": system,
        "seed": seed,
        "model_config": asdict(model_config),
        "test_metrics": flow_metrics(dump["prediction"], dump["target"]),
        "source_mars_checkpoint": str(source_path),
        "information_set": "unchanged MARS history/context/station/horizon inputs",
        "loss": "unchanged mars_flow.trainer.fit SmoothL1 pretrain/final losses",
        "timing": {
            "train_seconds": train_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    })
    paths = run_paths("matched_linear", system, seed)
    paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
    paths["dump"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "control": "matched_linear",
            "model_config": asdict(model_config),
            "model_state": model.state_dict(),
            "backbone_config": checkpoint["backbone_config"],
            "backbone_state": checkpoint["backbone_state"],
            "station_features": checkpoint["station_features"],
            "reliability": checkpoint["reliability"],
            "summary": summary,
        },
        REPO / paths["checkpoint"],
    )
    save_json(REPO / paths["metrics"], summary)
    np.savez(REPO / paths["dump"], **dump)
    print(
        f"matched_linear {system} seed {seed}: "
        f"station_score={summary['test_metrics']['station_score']:.6f} "
        f"train={train_seconds:.1f}s",
        flush=True,
    )
    return summary


def _raw_cache_path(system: str, seed: int) -> Path:
    return ROUND1 / "cache" / f"delta_adapter_raw_agcrn_{system}_seed{seed}.npz"


def _raw_backbone_cache(
    system: str,
    seed: int,
    *,
    data,
    config: dict,
    checkpoint: dict,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Cache raw all-split backbone predictions; never cache or update on GT."""
    path = _raw_cache_path(system, seed)
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    count = len(data.values) - model_config.history_steps - model_config.horizon_steps + 1
    expected_origins = np.arange(count, dtype=np.int64)
    if (REPO / path).exists():
        with np.load(REPO / path, allow_pickle=False) as payload:
            raw = np.asarray(payload["raw_prediction"], dtype=np.float32)
            origins = np.asarray(payload["origins"])
        expected = (count, model_config.horizon_steps, model_config.num_stations, 2)
        if raw.shape != expected or not np.array_equal(origins, expected_origins):
            raise ValueError(f"invalid raw backbone cache: {path}")
        return raw, 0.0

    started = time.perf_counter()
    backbone = freeze(
        build_backbone(
            checkpoint["backbone_config"], checkpoint["backbone_state"], device
        )
    )
    dataset = FlowWindowDataset(
        data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        return_index=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["data"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 0)),
    )
    predictions = []
    with torch.no_grad():
        for history, _target, _context, origins in loader:
            output = backbone(history.to(device), origins=origins.to(device))
            predictions.append(output["prediction"].cpu().numpy())
    raw = np.concatenate(predictions).astype(np.float32)
    test_slice = chronological_splits(
        count,
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=model_config.horizon_steps,
    )[2]
    if test_slice.start < test_slice.stop:
        # Match the reference test loader's terminal batch so CUDA rounding
        # cannot make the same frozen backbone fail the paired-array check.
        test_loader = DataLoader(
            dataset,
            batch_size=int(
                config["training"].get("batch_size", config["data"]["batch_size"])
            ),
            shuffle=False,
            num_workers=int(config["data"].get("num_workers", 0)),
            sampler=range(test_slice.start, test_slice.stop),
        )
        test_predictions = []
        with torch.no_grad():
            for history, _target, _context, origins in test_loader:
                output = backbone(history.to(device), origins=origins.to(device))
                test_predictions.append(output["prediction"].cpu().numpy())
        raw[test_slice] = np.concatenate(test_predictions).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(REPO / path, raw_prediction=raw, origins=expected_origins)
    return raw, time.perf_counter() - started


def _adapter_prediction(
    adapter: DeltaAdapter,
    raw: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = ADAPTER_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.ascontiguousarray(raw))),
        batch_size=batch_size,
        shuffle=False,
    )
    adapter.eval()
    predictions, corrections = [], []
    with torch.no_grad():
        for (raw_batch,) in loader:
            output = adapter(raw_batch.to(device))
            predictions.append(output["prediction"].cpu().numpy())
            corrections.append(output["correction"].cpu().numpy())
    return np.concatenate(predictions), np.concatenate(corrections)


def _adapter_station_score(
    adapter: DeltaAdapter,
    raw: np.ndarray,
    target: np.ndarray,
    *,
    device: torch.device,
) -> float:
    prediction, _ = _adapter_prediction(adapter, raw, device=device)
    return float(flow_metrics(prediction, target)["station_score"])


def evaluate_delta_adapter(
    adapter: DeltaAdapter,
    raw_test: np.ndarray,
    target_test: np.ndarray,
    *,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """One frozen offline test pass; there is no optimizer or update API."""
    prediction, correction = _adapter_prediction(adapter, raw_test, device=device)
    metrics = flow_metrics(prediction, target_test)
    return metrics, {
        "prediction": prediction,
        "correction": correction,
        "backbone": np.asarray(raw_test),
        "target": np.asarray(target_test),
    }


def select_delta_adapter(
    raw_train: np.ndarray,
    target_train: np.ndarray,
    raw_validation: np.ndarray,
    target_validation: np.ndarray,
    *,
    horizon_steps: int,
    num_stations: int,
    seed: int,
    device: torch.device,
    grid: list[dict[str, float | int]] | None = None,
    max_epochs: int = ADAPTER_MAX_EPOCHS,
    patience: int = ADAPTER_PATIENCE,
) -> tuple[DeltaAdapter, dict[str, object]]:
    """Fit candidates on train and select/early-stop only on validation MAE."""
    grid = DELTA_GRID if grid is None else grid
    train_dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(raw_train)),
        torch.from_numpy(np.ascontiguousarray(target_train)),
    )
    best_score = math.inf
    best_state = None
    best_config = None
    best_epoch = None
    candidates = []

    for candidate_index, raw_config in enumerate(grid):
        candidate_config = {
            "delta": float(raw_config["delta"]),
            "hidden": int(raw_config["hidden"]),
            "lr": float(raw_config["lr"]),
        }
        set_seed(seed)
        adapter = DeltaAdapter(
            horizon_steps=horizon_steps,
            num_stations=num_stations,
            hidden=candidate_config["hidden"],
            delta=candidate_config["delta"],
        ).to(device)
        optimizer = torch.optim.Adam(adapter.parameters(), lr=candidate_config["lr"])
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=ADAPTER_BATCH_SIZE,
            shuffle=True,
            generator=generator,
        )
        candidate_best = math.inf
        candidate_state = None
        candidate_best_epoch = 0
        stale = 0
        history = []
        for epoch in range(1, max_epochs + 1):
            adapter.train()
            losses = []
            for raw_batch, target_batch in train_loader:
                raw_batch = raw_batch.to(device)
                target_batch = target_batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                output = adapter(raw_batch)
                loss = F.smooth_l1_loss(output["prediction"], target_batch)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            validation_score = _adapter_station_score(
                adapter, raw_validation, target_validation, device=device
            )
            history.append({
                "epoch": epoch,
                "train_smooth_l1": float(np.mean(losses)),
                "validation_station_score": validation_score,
            })
            if validation_score < candidate_best:
                candidate_best = validation_score
                candidate_state = copy.deepcopy(adapter.state_dict())
                candidate_best_epoch = epoch
                stale = 0
            else:
                stale += 1
            if patience > 0 and stale >= patience:
                break
        candidates.append({
            "candidate_index": candidate_index,
            "config": candidate_config,
            "selected_validation_station_score": candidate_best,
            "best_epoch": candidate_best_epoch,
            "epochs_ran": len(history),
            "history": history,
        })
        if candidate_best < best_score:
            best_score = candidate_best
            best_state = candidate_state
            best_config = candidate_config
            best_epoch = candidate_best_epoch
        del adapter, optimizer, candidate_state

    if best_config is None or best_state is None:
        raise ValueError("delta grid must contain at least one candidate")
    selected = DeltaAdapter(
        horizon_steps=horizon_steps,
        num_stations=num_stations,
        hidden=best_config["hidden"],
        delta=best_config["delta"],
    ).to(device)
    selected.load_state_dict(best_state)
    selection = {
        "selection_data": "validation only",
        "selection_metric": "station_score (entry/exit MAE), matching MARS",
        "grid": grid,
        "candidates": candidates,
        "selected_config": best_config,
        "selected_validation_station_score": best_score,
        "selected_epoch": best_epoch,
        "batch_size": ADAPTER_BATCH_SIZE,
        "max_epochs": max_epochs,
        "patience": patience,
        "optimizer": "Adam with one fixed candidate LR; no LR scheduler",
        "training_loss": "SmoothL1 on final non-negative prediction",
    }
    return selected, selection


def run_delta_adapter(
    system: str, seed: int, *, device_name: str = "auto"
) -> dict[str, object]:
    started = time.perf_counter()
    device = select_device(device_name)
    config = load_config(REPO / CONFIGS[system])
    data = load_prepared_data(REPO / config["data"]["prepared_path"])
    source_path = _source_checkpoint_path(system, seed)
    checkpoint = torch.load(REPO / source_path, map_location="cpu")
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    raw, cache_seconds = _raw_backbone_cache(
        system,
        seed,
        data=data,
        config=config,
        checkpoint=checkpoint,
        device=device,
    )
    targets = _targets_all(
        data.values, model_config.history_steps, model_config.horizon_steps
    )
    train_slice, validation_slice, test_slice = chronological_splits(
        len(raw),
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=model_config.horizon_steps,
    )
    train_started = time.perf_counter()
    adapter, selection = select_delta_adapter(
        raw[train_slice],
        targets[train_slice],
        raw[validation_slice],
        targets[validation_slice],
        horizon_steps=model_config.horizon_steps,
        num_stations=model_config.num_stations,
        seed=seed,
        device=device,
    )
    tuning_seconds = time.perf_counter() - train_started

    # Selection is complete before test targets are passed to this frozen pass.
    freeze(adapter)
    test_metrics, test_dump = evaluate_delta_adapter(
        adapter,
        raw[test_slice],
        targets[test_slice],
        device=device,
    )
    test_dump["origins"] = np.arange(
        test_slice.start, test_slice.stop, dtype=np.int64
    )
    summary = {
        "control": "delta_adapter",
        "system": system,
        "seed": seed,
        "selection": selection,
        "test_metrics": test_metrics,
        "protocol": {
            "online": False,
            "test_updates": False,
            "train_split_only_for_fitting": True,
            "validation_only_for_selection_and_early_stopping": True,
            "backbone_frozen": True,
            "adapter_frozen_for_test": True,
            "x_input_path": False,
            "joint_xy_checkpoint_reused": False,
        },
        "source": {
            "reference_commit": ADA_Y_REFERENCE_COMMIT,
            "implementation": "output-only experimental adaptation of Ada-Y; not an official baseline",
            "structure": "flatten(raw)->Linear/ReLU/InstanceNorm1d/Linear/ReLU/InstanceNorm1d/Linear->tanh*delta; additive; clip_min(0)",
            "source_mars_checkpoint_for_backbone_only": str(source_path),
        },
        "timing": {
            "raw_cache_seconds": cache_seconds,
            "validation_tuning_seconds": tuning_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }
    paths = run_paths("delta_adapter", system, seed)
    paths["checkpoint"].parent.mkdir(parents=True, exist_ok=True)
    paths["dump"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "control": "delta_adapter_output_only",
            "adapter_config": {
                "horizon_steps": model_config.horizon_steps,
                "num_stations": model_config.num_stations,
                **selection["selected_config"],
            },
            "adapter_state": adapter.state_dict(),
            "selected_validation_station_score": selection[
                "selected_validation_station_score"
            ],
        },
        REPO / paths["checkpoint"],
    )
    save_json(REPO / paths["metrics"], summary)
    np.savez(REPO / paths["dump"], **test_dump)
    print(
        f"delta_adapter {system} seed {seed}: "
        f"config={selection['selected_config']} "
        f"station_score={test_metrics['station_score']:.6f} "
        f"tuning={tuning_seconds:.1f}s",
        flush=True,
    )
    return summary


def build_report(
    control: str, *, replicates: int = BOOTSTRAP_REPLICATES
) -> dict[str, object]:
    if control not in REPORT_PATHS:
        raise ValueError("unknown control")
    systems = {}
    checks = {
        "expected_run_count": True,
        "same_window_pairing": True,
        "same_frozen_backbone": True,
        "nonnegative_predictions": True,
        "bounded_corrections": True,
    }
    run_count = 0
    for system, seeds in SYSTEM_SEEDS.items():
        rng = np.random.default_rng(RNG_SEED)
        per_seed = {}
        differences = {"paired_vs_mars": [], "paired_vs_backbone": []}
        control_scores = []
        for seed in seeds:
            paths = run_paths(control, system, seed)
            run = _load_json(REPO / paths["metrics"])
            dump = _load_dump(REPO / paths["dump"])
            reference = _load_dump(REPO / _source_dump_path(system, seed))
            run_count += 1
            aligned = (
                np.array_equal(dump["origins"], reference["origins"])
                and np.array_equal(dump["target"], reference["target"])
            )
            checks["same_window_pairing"] &= aligned
            if not aligned:
                raise ValueError(f"unaligned {control} run: {system} seed {seed}")
            backbone_same = np.allclose(
                dump["backbone"], reference["backbone"], rtol=0.0, atol=1e-5
            )
            checks["same_frozen_backbone"] &= bool(backbone_same)
            checks["nonnegative_predictions"] &= bool(np.all(dump["prediction"] >= 0.0))
            mars_difference = paired_differences(
                dump["prediction"], reference["prediction"], dump["target"]
            )
            clipped_backbone = np.clip(reference["backbone"], 0.0, None)
            backbone_difference = paired_differences(
                dump["prediction"], clipped_backbone, dump["target"]
            )
            differences["paired_vs_mars"].append(mars_difference)
            differences["paired_vs_backbone"].append(backbone_difference)
            control_score = float(flow_metrics(dump["prediction"], dump["target"])["station_score"])
            control_scores.append(control_score)
            row = {
                "seed": seed,
                "metrics": detailed_metrics(dump["prediction"], dump["target"]),
                "mars_metrics": detailed_metrics(reference["prediction"], reference["target"]),
                "clipped_backbone_metrics": detailed_metrics(clipped_backbone, dump["target"]),
                "paired_difference": {
                    "vs_mars": float(mars_difference.mean()),
                    "vs_clipped_backbone": float(backbone_difference.mean()),
                    "direction": "reference minus control; positive favors control",
                },
                "timing": run["timing"],
                "paths": {name: str(path) for name, path in paths.items()},
            }
            if control == "matched_linear":
                source_checkpoint = torch.load(
                    REPO / _source_checkpoint_path(system, seed), map_location="cpu"
                )
                protocol_same = (
                    run["model_config"]
                    == asdict(MARSFlowConfig(**source_checkpoint["model_config"]))
                    and run["training_config"]
                    == source_checkpoint["summary"]["training_config"]
                )
                bound = float(run["model_config"]["residual_bound"])
                checks["bounded_corrections"] &= bool(
                    np.max(np.abs(dump["correction"])) <= bound + 1e-5
                )
                checks["matched_mars_protocol"] = (
                    checks.get("matched_mars_protocol", True)
                    and protocol_same
                    and bound == RESIDUAL_BOUND
                    and run["loss"].startswith("unchanged mars_flow.trainer.fit")
                )
                row["training_config"] = run["training_config"]
                row["best_validation_metrics"] = run["best_validation_metrics"]
            else:
                selection = run["selection"]
                selected_score = selection["selected_validation_station_score"]
                candidate_scores = [
                    candidate["selected_validation_station_score"]
                    for candidate in selection["candidates"]
                ]
                selection_ok = (
                    len(candidate_scores) == len(DELTA_GRID)
                    and selected_score == min(candidate_scores)
                    and selection["selection_data"] == "validation only"
                    and selection["max_epochs"] == ADAPTER_MAX_EPOCHS
                    and selection["patience"] == ADAPTER_PATIENCE
                    and selection["batch_size"] == ADAPTER_BATCH_SIZE
                )
                protocol = run["protocol"]
                protocol_ok = (
                    protocol["online"] is False
                    and protocol["test_updates"] is False
                    and protocol["train_split_only_for_fitting"] is True
                    and protocol["validation_only_for_selection_and_early_stopping"] is True
                    and protocol["backbone_frozen"] is True
                    and protocol["adapter_frozen_for_test"] is True
                    and protocol["x_input_path"] is False
                    and protocol["joint_xy_checkpoint_reused"] is False
                )
                checks["validation_only_selection"] = (
                    checks.get("validation_only_selection", True) and selection_ok
                )
                checks["strict_offline_test"] = (
                    checks.get("strict_offline_test", True) and protocol_ok
                )
                delta = float(selection["selected_config"]["delta"])
                checks["bounded_corrections"] &= bool(
                    np.max(np.abs(dump["correction"])) <= delta + 1e-5
                )
                row["selection"] = selection
                row["protocol"] = protocol
            per_seed[str(seed)] = row
        summary = {
            "control_station_score_mean": float(np.mean(control_scores)),
            "control_station_score_sd": float(np.std(control_scores, ddof=1)),
            "control_station_score_per_seed": control_scores,
        }
        for name, values in differences.items():
            summary[name] = paired_summary(values, replicates=replicates, rng=rng)
        systems[system] = {"seeds": seeds, "per_seed": per_seed, "summary": summary}
    checks["expected_run_count"] = run_count == sum(map(len, SYSTEM_SEEDS.values()))
    checks["all_passed"] = all(checks.values())
    protocol: dict[str, object] = {
        "backbone": "AGCRN, frozen and reused from each matched MARS checkpoint",
        "split": "existing chronological train/validation/test protocol",
        "paired_direction": "reference minus control; positive favors control",
        "bootstrap": {
            "method": "hierarchical seed and circular moving-block",
            "replicates": replicates,
            "rng_seed": RNG_SEED,
        },
    }
    if control == "matched_linear":
        protocol.update({
            "head": "same MARS forward and information set; nonlinear history MLP replaced by Linear",
            "training": "same fit/AdamW/loss/epochs/early stopping as the matched checkpoint",
            "residual_bound": RESIDUAL_BOUND,
            "output_clip": "clamp_min(0), inherited from MARSFlow",
        })
    else:
        protocol.update({
            "name": "delta-Adapter output-only strict-offline experimental adaptation",
            "source_reference_commit": ADA_Y_REFERENCE_COMMIT,
            "official_ready_made_baseline_claimed": False,
            "online": False,
            "test_updates": False,
            "grid": DELTA_GRID,
            "grid_provenance": "small independent validation grid for these datasets, not an official grid",
            "batch_size": ADAPTER_BATCH_SIZE,
            "max_epochs": ADAPTER_MAX_EPOCHS,
            "patience": ADAPTER_PATIENCE,
            "lr_schedule": "none; fixed candidate learning rate",
            "selection_metric": "validation station_score, matching MARS",
            "raw_cache_root": "outputs/round1/cache",
        })
    return {
        "control": control,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "coverage": {
            "shanghai_seeds": SYSTEM_SEEDS["shanghai"],
            "hangzhou_seeds": SYSTEM_SEEDS["hangzhou"],
        },
        "configs": {name: str(path) for name, path in CONFIGS.items()},
        "commands": [
            f"python scripts/fair_correction_controls.py --control {control} --system {system} --seeds {' '.join(map(str, seeds))}"
            for system, seeds in SYSTEM_SEEDS.items()
        ],
        "protocol": protocol,
        "systems": systems,
        "outputs": {
            "report": str(REPORT_PATHS[control]),
            "artifact_root": str(ARTIFACT_ROOT / control),
        },
        "verification": checks,
    }


def _assert_finite(payload: object) -> None:
    if isinstance(payload, dict):
        for value in payload.values():
            _assert_finite(value)
    elif isinstance(payload, list):
        for value in payload:
            _assert_finite(value)
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise ValueError("report contains a non-finite number")


def main(argv: list[str] | None = None) -> dict[str, object] | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", choices=sorted(REPORT_PATHS), required=True)
    parser.add_argument("--system", choices=sorted(SYSTEM_SEEDS))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args(argv)
    if args.report_only:
        if args.system is not None or args.seeds is not None:
            raise ValueError("--report-only does not accept --system/--seeds")
        started = time.perf_counter()
        report = build_report(args.control, replicates=args.replicates)
        report["report_runtime_seconds"] = time.perf_counter() - started
        _assert_finite(report)
        save_json(REPO / REPORT_PATHS[args.control], report)
        print(json.dumps({
            "output": str(REPORT_PATHS[args.control]),
            "verification": report["verification"],
            "summaries": {
                system: row["summary"] for system, row in report["systems"].items()
            },
        }, indent=2))
        return report

    if args.system is None:
        raise ValueError("training requires --system")
    seeds = SYSTEM_SEEDS[args.system] if args.seeds is None else args.seeds
    unknown = sorted(set(seeds) - set(SYSTEM_SEEDS[args.system]))
    if unknown or len(set(seeds)) != len(seeds):
        raise ValueError(f"invalid or duplicate seeds for {args.system}: {unknown}")
    runner = run_matched_linear if args.control == "matched_linear" else run_delta_adapter
    for seed in seeds:
        runner(args.system, seed, device_name=args.device)
    return None


if __name__ == "__main__":
    main()
