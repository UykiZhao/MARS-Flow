from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass(frozen=True)
class PreparedFlowData:
    values: np.ndarray
    station_ids: np.ndarray
    time_keys: np.ndarray

    def validate(self) -> None:
        if self.values.ndim != 3:
            raise ValueError("values must have shape [time, station, feature]")
        if self.values.shape[-1] != 2:
            raise ValueError("the final value dimension must contain entry and exit flow")
        if self.station_ids.shape != (self.values.shape[1],):
            raise ValueError("station_ids length does not match the station dimension")
        if self.time_keys.shape != (self.values.shape[0], 2):
            raise ValueError("time_keys must have shape [time, 2]")
        if not np.isfinite(self.values).all():
            raise ValueError("values contain non-finite entries")


def _normalized_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {column: str(column).strip() for column in frame.columns}
    return frame.rename(columns=renamed)


def prepare_flow_csv(path: Path) -> PreparedFlowData:
    frame = _normalized_columns(pd.read_csv(path, skipinitialspace=True))
    required = ["date", "timeslot", "station", "inFlow", "outFlow"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    frame = frame[required].sort_values(["date", "timeslot", "station"])
    station_ids = np.asarray(
        sorted(int(value) for value in frame["station"].unique()),
        dtype=np.int64,
    )
    time_frame = (
        frame[["date", "timeslot"]]
        .drop_duplicates()
        .sort_values(["date", "timeslot"])
    )
    index = pd.MultiIndex.from_frame(time_frame)
    channels: list[np.ndarray] = []
    for column in ["inFlow", "outFlow"]:
        pivot = (
            frame.pivot_table(
                index=["date", "timeslot"],
                columns="station",
                values=column,
                aggfunc="sum",
            )
            .reindex(index=index, columns=station_ids.tolist())
            .fillna(0.0)
        )
        channels.append(pivot.to_numpy(dtype=np.float32))

    data = PreparedFlowData(
        values=np.stack(channels, axis=-1),
        station_ids=station_ids,
        time_keys=time_frame[["date", "timeslot"]].to_numpy(dtype=np.int64),
    )
    data.validate()
    return data


def save_prepared_data(path: Path, data: PreparedFlowData) -> None:
    data.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        values=data.values.astype(np.float32),
        station_ids=data.station_ids.astype(np.int64),
        time_keys=data.time_keys.astype(np.int64),
    )


def load_prepared_data(path: Path) -> PreparedFlowData:
    with np.load(path, allow_pickle=False) as payload:
        data = PreparedFlowData(
            values=np.asarray(payload["values"], dtype=np.float32),
            station_ids=np.asarray(payload["station_ids"], dtype=np.int64),
            time_keys=np.asarray(payload["time_keys"], dtype=np.int64),
        )
    data.validate()
    return data


class FlowWindowDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        values: np.ndarray,
        *,
        history_steps: int,
        horizon_steps: int,
        context_features: np.ndarray | None = None,
        return_index: bool = False,
        target_values: np.ndarray | None = None,
    ) -> None:
        if values.ndim != 3:
            raise ValueError("values must have shape [time, station, feature]")
        self.values = values.astype(np.float32)
        self.history_steps = int(history_steps)
        self.horizon_steps = int(horizon_steps)
        self.return_index = bool(return_index)
        self.target_values = (
            self.values
            if target_values is None
            else np.asarray(target_values, dtype=np.float32)
        )
        if self.target_values.shape != self.values.shape:
            raise ValueError(
                "target_values must match the history values shape, got "
                f"{self.target_values.shape} vs {self.values.shape}"
            )
        self.length = max(
            0,
            len(values) - self.history_steps - self.horizon_steps + 1,
        )
        self.context_features = (
            None
            if context_features is None
            else np.asarray(context_features, dtype=np.float32)
        )
        if self.context_features is not None:
            expected = (
                self.length,
                self.horizon_steps,
                values.shape[1],
            )
            if self.context_features.shape[:3] != expected:
                raise ValueError(
                    "context_features must start with shape "
                    f"{expected}, got {tuple(self.context_features.shape)}"
                )

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        start = int(index)
        history_end = start + self.history_steps
        target_end = history_end + self.horizon_steps
        history = torch.from_numpy(self.values[start:history_end])
        target = torch.from_numpy(self.target_values[history_end:target_end])
        batch: tuple[torch.Tensor, ...]
        if self.context_features is None:
            batch = (history, target)
        else:
            batch = (history, target, torch.from_numpy(self.context_features[start]))
        if self.return_index:
            if len(batch) == 2:
                batch = (*batch, torch.zeros(0))
            batch = (*batch, torch.tensor(start, dtype=torch.long))
        return batch


def chronological_splits(
    length: int,
    *,
    train_ratio: float,
    validation_ratio: float,
    horizon_steps: int,
) -> tuple[slice, slice, slice]:
    """Create chronological splits with disjoint target timestamps."""

    length = int(length)
    horizon_steps = int(horizon_steps)
    if length < 0:
        raise ValueError("length must be non-negative")
    if horizon_steps < 1:
        raise ValueError("horizon_steps must be at least 1")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    if not 0.0 <= validation_ratio < 1.0:
        raise ValueError("validation_ratio must be in [0, 1)")
    if train_ratio + validation_ratio >= 1.0:
        raise ValueError("train_ratio + validation_ratio must be below 1")

    train_end = int(length * train_ratio)
    validation_end = train_end + int(length * validation_ratio)
    if length and train_end == 0:
        train_end = 1
    validation_end = min(max(validation_end, train_end), length)
    purge = horizon_steps - 1
    validation_start = min(train_end + purge, validation_end)
    test_start = min(validation_end + purge, length)
    return (
        slice(0, train_end),
        slice(validation_start, validation_end),
        slice(test_start, length),
    )


def training_observation_stop(
    train_slice: slice,
    *,
    history_steps: int,
    horizon_steps: int,
    observation_count: int,
) -> int:
    return min(
        observation_count,
        int(train_slice.stop or 0) + history_steps + horizon_steps - 1,
    )


def make_loaders(
    values: np.ndarray,
    *,
    history_steps: int,
    horizon_steps: int,
    batch_size: int,
    train_ratio: float,
    validation_ratio: float,
    num_workers: int = 0,
    context_features: np.ndarray | None = None,
    return_index: bool = False,
    target_values: np.ndarray | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, tuple[slice, slice, slice]]:
    dataset = FlowWindowDataset(
        values,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        context_features=context_features,
        return_index=return_index,
        target_values=target_values,
    )
    split_slices = chronological_splits(
        len(dataset),
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        horizon_steps=horizon_steps,
    )
    subsets = [
        Subset(dataset, range(int(part.start or 0), int(part.stop or 0)))
        for part in split_slices
    ]
    if any(len(subset) == 0 for subset in subsets):
        sizes = tuple(len(subset) for subset in subsets)
        raise ValueError(f"dataset is too short for non-empty train/validation/test splits: {sizes}")
    loaders = (
        DataLoader(
            subsets[0],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        DataLoader(
            subsets[1],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        DataLoader(
            subsets[2],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    )
    return (*loaders, split_slices)
