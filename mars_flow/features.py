from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .backbone import extract_prediction


def _safe_scale(values: np.ndarray) -> np.ndarray:
    maximum = float(np.max(np.abs(values))) if values.size else 0.0
    if maximum <= 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return (values / maximum).astype(np.float32)


def build_od_prior(
    path: Path,
    station_ids: np.ndarray,
    *,
    allowed_time_keys: set[tuple[int, int]],
    chunk_size: int = 250_000,
) -> np.ndarray:
    station_to_index = {
        int(station): index for index, station in enumerate(station_ids.tolist())
    }
    prior = np.zeros((len(station_ids), len(station_ids)), dtype=np.float32)

    for chunk in pd.read_csv(path, chunksize=chunk_size, skipinitialspace=True):
        chunk = chunk.rename(columns={column: str(column).strip() for column in chunk.columns})
        required = {
            "date",
            "timeslot",
            "originStation",
            "destinationStation",
            "Flow",
        }
        missing = sorted(required - set(chunk.columns))
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        time_mask = [
            (int(date), int(slot)) in allowed_time_keys
            for date, slot in chunk[["date", "timeslot"]].itertuples(
                index=False,
                name=None,
            )
        ]
        filtered = chunk.loc[time_mask]
        filtered = filtered[
            filtered["originStation"].isin(station_to_index)
            & filtered["destinationStation"].isin(station_to_index)
        ]
        if filtered.empty:
            continue
        grouped = filtered.groupby(
            ["originStation", "destinationStation"],
            as_index=False,
        )["Flow"].sum()
        for row in grouped.itertuples(index=False):
            origin = station_to_index[int(row.originStation)]
            destination = station_to_index[int(row.destinationStation)]
            prior[origin, destination] += float(row.Flow)

    if prior.sum() > 0:
        prior = np.log1p(prior)
        prior /= max(float(prior.max()), 1e-8)
    return prior.astype(np.float32)


def build_station_features(
    values: np.ndarray,
    od_prior: np.ndarray | None,
    *,
    training_stop: int,
) -> np.ndarray:
    training_values = values[:training_stop]
    if len(training_values) == 0:
        raise ValueError("the training observation range is empty")
    entry = training_values[..., 0]
    exit_flow = training_values[..., 1]
    entry_mean = _safe_scale(entry.mean(axis=0))
    exit_mean = _safe_scale(exit_flow.mean(axis=0))
    entry_std = _safe_scale(entry.std(axis=0))
    exit_std = _safe_scale(exit_flow.std(axis=0))
    if od_prior is None:
        od_out = np.zeros_like(entry_mean)
        od_in = np.zeros_like(entry_mean)
    else:
        expected = (values.shape[1], values.shape[1])
        if tuple(od_prior.shape) != expected:
            raise ValueError(f"od_prior must have shape {expected}")
        od_out = _safe_scale(od_prior.sum(axis=1))
        od_in = _safe_scale(od_prior.sum(axis=0))
    imbalance = od_out - od_in
    return np.stack(
        [
            entry_mean,
            exit_mean,
            entry_std,
            exit_std,
            od_out,
            od_in,
            imbalance,
        ],
        axis=-1,
    ).astype(np.float32)


def backbone_residual_reliability(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    horizon_steps: int,
    num_stations: int,
) -> dict[str, np.ndarray]:
    absolute_sum = np.zeros((horizon_steps, num_stations, 2), dtype=np.float64)
    signed_sum = np.zeros_like(absolute_sum)
    sample_count = 0
    backbone.eval()
    with torch.no_grad():
        for batch in loader:
            history, target = batch[:2]
            origins = batch[3] if len(batch) >= 4 else None
            history = history.to(device)
            target = target.to(device)
            if origins is not None:
                origins = origins.to(device)
            prediction = extract_prediction(backbone(history, origins))
            residual = (target - prediction).detach().cpu().numpy()
            absolute_sum += np.abs(residual).sum(axis=0)
            signed_sum += residual.sum(axis=0)
            sample_count += residual.shape[0]
    denominator = max(sample_count, 1)
    return {
        "absolute_mean": _safe_scale(absolute_sum / denominator),
        "signed_mean": _safe_scale(signed_sum / denominator),
    }


def backbone_residual_neighbor_weights(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_stations: int,
    top_k: int,
) -> np.ndarray:
    """Row-normalized top-k signed-correlation weights of training residuals."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    residuals: list[np.ndarray] = []
    backbone.eval()
    with torch.no_grad():
        for batch in loader:
            history, target = batch[:2]
            origins = batch[3] if len(batch) >= 4 else None
            history = history.to(device)
            target = target.to(device)
            if origins is not None:
                origins = origins.to(device)
            prediction = extract_prediction(backbone(history, origins))
            residual = (target - prediction).detach()
            residuals.append(
                residual.mean(dim=(1, 3)).cpu().numpy().astype(np.float64)
            )
    if not residuals:
        raise ValueError("cannot derive neighbors from an empty loader")
    matrix = np.concatenate(residuals, axis=0)
    if matrix.shape[1] != num_stations:
        raise ValueError(
            f"residual station count {matrix.shape[1]} does not match {num_stations}"
        )
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    scale = centered.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    normalized = centered / scale
    correlation = (normalized.T @ normalized) / max(matrix.shape[0], 1)
    np.fill_diagonal(correlation, 0.0)

    k = min(int(top_k), num_stations - 1)
    weights = np.zeros((num_stations, num_stations), dtype=np.float32)
    for row in range(num_stations):
        ranked = np.argpartition(-np.abs(correlation[row]), k - 1)[:k]
        selected = correlation[row, ranked]
        total = float(np.abs(selected).sum())
        if total > 1e-8:
            weights[row, ranked] = (selected / total).astype(np.float32)
    return weights


def _day_of_week(date_value: int) -> int:
    try:
        return dt.datetime.strptime(str(int(date_value)), "%Y%m%d").weekday()
    except ValueError:
        return int(date_value) % 7


def build_context_features(
    *,
    values: np.ndarray,
    time_keys: np.ndarray,
    station_features: np.ndarray,
    history_steps: int,
    horizon_steps: int,
    reliability: dict[str, np.ndarray],
) -> np.ndarray:
    window_count = max(0, len(values) - history_steps - horizon_steps + 1)
    station_count = values.shape[1]
    max_slot = int(time_keys[:, 1].max()) if len(time_keys) else 1
    slot_period = float(max_slot + 1)
    context = np.zeros(
        (window_count, horizon_steps, station_count, 16),
        dtype=np.float32,
    )
    od_context = station_features[:, 4:7]

    for window_index in range(window_count):
        for horizon_index in range(horizon_steps):
            target_index = window_index + history_steps + horizon_index
            date_value, slot_value = time_keys[target_index]
            slot_angle = 2.0 * np.pi * float(slot_value) / max(slot_period, 1.0)
            week_angle = 2.0 * np.pi * float(_day_of_week(int(date_value))) / 7.0
            temporal = np.asarray(
                [
                    np.sin(slot_angle),
                    np.cos(slot_angle),
                    np.sin(week_angle),
                    np.cos(week_angle),
                    float(horizon_index + 1) / float(horizon_steps),
                ],
                dtype=np.float32,
            )
            context[window_index, horizon_index, :, 0:5] = temporal
            context[window_index, horizon_index, :, 5:7] = reliability[
                "absolute_mean"
            ][horizon_index]
            context[window_index, horizon_index, :, 7:9] = reliability[
                "signed_mean"
            ][horizon_index]
            context[window_index, horizon_index, :, 9:12] = od_context
            # Channels 12:16 are reserved for optional data-availability flags.
    return context
