"""Station-history blackout stress test with training-only input repair.

Reproduces the paper's top-30 demand-station blackout protocol on frozen
checkpoints (no retraining) and compares input-repair strategies whose
statistics are estimated on the training split only:

- zero: literal zero replacement (paper baseline)
- slot_mean: station/channel mean at the same ten-minute ordinal (paper's
  "training-only imputation")
- dow_slot_mean: mean at the same (day-of-week, slot) cell, falling back to
  the slot mean for sparse cells
- kriging_slot / kriging_dow: the corresponding mean plus a real-time
  neighbour-deviation correction, with weights from training-period
  residual correlations (top-k unmasked neighbours, row-normalized)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.agcrn_backbone import build_backbone
from mars_flow.backbone import extract_prediction, freeze
from mars_flow.data import (
    chronological_splits,
    load_prepared_data,
    make_loaders,
    training_observation_stop,
)
from mars_flow.features import _day_of_week, build_context_features
from mars_flow.metrics import flow_metrics
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device


def _scores(
    model: MARSFlow,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    masked: np.ndarray,
) -> dict[str, float]:
    model.eval()
    predictions: list[np.ndarray] = []
    backbones: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            history = batch[0].to(device)
            target = batch[1].to(device)
            context = batch[2].to(device) if len(batch) >= 3 else None
            origins = batch[3].to(device) if len(batch) >= 4 else None
            output = model(history, context, origins=origins)
            predictions.append(output["prediction"].cpu().numpy())
            backbones.append(output["backbone_prediction"].cpu().numpy())
            targets.append(target.cpu().numpy())
    prediction = np.concatenate(predictions)
    backbone = np.concatenate(backbones)
    target = np.concatenate(targets)
    result = {
        "global": flow_metrics(prediction, target)["station_score"],
        "backbone_global": flow_metrics(backbone, target)["station_score"],
    }
    masked = np.asarray(masked)
    if masked.size:
        result["masked"] = flow_metrics(
            prediction[:, :, masked, :], target[:, :, masked, :]
        )["station_score"]
        result["backbone_masked"] = flow_metrics(
            backbone[:, :, masked, :], target[:, :, masked, :]
        )["station_score"]
    return result


def _build_imputers(
    values: np.ndarray,
    time_keys: np.ndarray,
    training_stop: int,
    masked: np.ndarray,
    neighbor_k: int,
) -> dict[str, np.ndarray]:
    slots = np.zeros(len(time_keys), dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, time_keys[1:, 0] != time_keys[:-1, 0]])
    bounds = np.append(starts, len(time_keys))
    for start, end in zip(bounds[:-1], bounds[1:]):
        slots[start:end] = np.arange(end - start, dtype=np.int64)
    dows = np.asarray([_day_of_week(int(d)) for d in time_keys[:, 0]], dtype=np.int64)
    station_count = values.shape[1]
    masked = np.asarray(masked)
    unmasked = np.setdiff1d(np.arange(station_count), masked)

    train = slice(0, training_stop)
    slot_ids = slots[train]
    slot_count = int(slots.max()) + 1

    slot_mean = np.zeros((slot_count, station_count, 2), dtype=np.float64)
    slot_n = np.zeros(slot_count, dtype=np.int64)
    for s in range(slot_count):
        rows = values[train][slot_ids == s]
        slot_n[s] = len(rows)
        slot_mean[s] = rows.mean(axis=0)

    dow_slot_mean = np.zeros((7, slot_count, station_count, 2), dtype=np.float64)
    dow_slot_n = np.zeros((7, slot_count), dtype=np.int64)
    dow_ids = dows[train]
    for d in range(7):
        for s in range(slot_count):
            rows = values[train][(dow_ids == d) & (slot_ids == s)]
            dow_slot_n[d, s] = len(rows)
            if len(rows):
                dow_slot_mean[d, s] = rows.mean(axis=0)
            else:
                dow_slot_mean[d, s] = slot_mean[s]
    sparse = dow_slot_n < 3
    dow_slot_mean[sparse] = slot_mean[np.newaxis, :, :, :].repeat(7, axis=0)[sparse]

    mu_slot = slot_mean[slots]
    mu_dow = dow_slot_mean[dows, slots]

    deviation = (values[train] - mu_slot[train]).mean(axis=2)
    centered = deviation - deviation.mean(axis=0, keepdims=True)
    scale = centered.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    corr = ((centered / scale).T @ (centered / scale)) / max(len(centered), 1)

    weights = np.zeros((station_count, len(masked)), dtype=np.float64)
    for col, m in enumerate(masked):
        candidates = corr[m, unmasked]
        k = min(neighbor_k, len(unmasked))
        ranked = np.argpartition(-np.abs(candidates), k - 1)[:k]
        selected = candidates[ranked]
        total = float(np.abs(selected).sum())
        if total > 1e-8:
            weights[unmasked[ranked], col] = selected / total

    imputers: dict[str, np.ndarray] = {}
    zero = values.copy()
    zero[:, masked, :] = 0.0
    imputers["zero"] = zero

    slot_filled = values.copy()
    slot_filled[:, masked, :] = mu_slot[:, masked, :]
    imputers["slot_mean"] = slot_filled

    dow_filled = values.copy()
    dow_filled[:, masked, :] = mu_dow[:, masked, :]
    imputers["dow_slot_mean"] = dow_filled

    dev_slot = values - mu_slot
    kriged_slot = values.copy()
    kriged_slot[:, masked, :] = mu_slot[:, masked, :] + np.einsum(
        "tnc,nj->tjc", dev_slot, weights
    )
    imputers["kriging_slot"] = kriged_slot

    dev_dow = values - mu_dow
    kriged_dow = values.copy()
    kriged_dow[:, masked, :] = mu_dow[:, masked, :] + np.einsum(
        "tnc,nj->tjc", dev_dow, weights
    )
    imputers["kriging_dow"] = kriged_dow

    return imputers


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
            "neighbors": int(args.neighbors),
            "training_stop": int(training_stop),
            "masked_stations": [int(m) for m in masked],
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

        imputers = _build_imputers(
            data.values,
            data.time_keys,
            training_stop,
            masked,
            args.neighbors,
        )
        imputers = {"clean": data.values, **imputers}

        seed_results: dict[str, dict[str, float]] = {}
        for name, values_in in imputers.items():
            _, _, test_loader, _ = make_loaders(
                values_in,
                history_steps=model_config.history_steps,
                horizon_steps=model_config.horizon_steps,
                batch_size=int(data_config["batch_size"]),
                train_ratio=float(data_config["train_ratio"]),
                validation_ratio=float(data_config["validation_ratio"]),
                num_workers=int(data_config.get("num_workers", 0)),
                context_features=context_features,
                return_index=needs_origins,
                target_values=data.values,
            )
            seed_results[name] = _scores(model, test_loader, device, masked)
            print(
                f"{seed_tag} {name}: global {seed_results[name]['global']:.4f} "
                f"masked {seed_results[name].get('masked', float('nan')):.4f}",
                flush=True,
            )
        results["seeds"][seed_tag] = seed_results

    save_json(resolve_path(repository_root, args.output), results)
    print(f"saved outage study to {args.output}")
    return results


if __name__ == "__main__":
    main()
