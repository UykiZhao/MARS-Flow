"""STAEformer backbone adapter.

Wraps the official STAEformer source (``third_party/STAEformer``,
XDZhelheim/STAEformer, CIKM 2023) behind the repository's frozen-backbone
contract: forward takes a history tensor of shape
``[batch, history, station, feature]`` on the native passenger-count scale
plus the window origins, and returns ``{"prediction": [batch, horizon,
station, feature]}`` on the same scale.

Time channels follow the official convention: time-of-day is the slot index
within the operating day (embedding table ``steps_per_day``) and day-of-week
comes from the calendar date, so test-period embeddings always lie inside the
training range. The wrapper stores both as buffers derived from the panel
``time_keys``.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch
from torch import nn

_STAEformer_FILE = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "STAEformer"
    / "model"
    / "STAEformer.py"
)
_spec = importlib.util.spec_from_file_location("staeformer_official", _STAEformer_FILE)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load official STAEformer from {_STAEformer_FILE}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_OfficialSTAEformer = _module.STAEformer


@dataclass(frozen=True)
class STAEformerBackboneConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    steps_per_day: int = 102
    input_embedding_dim: int = 24
    tod_embedding_dim: int = 24
    dow_embedding_dim: int = 24
    adaptive_embedding_dim: int = 80
    feed_forward_dim: int = 256
    num_heads: int = 4
    num_layers: int = 3
    dropout: float = 0.1
    # ``within_day`` (official convention) indexes time-of-day by the slot
    # inside the operating day; ``panel_global`` reproduces the original
    # compatibility adapter, which indexed the learned embedding by the
    # panel-global slot counter with ``steps_per_day`` set to the panel
    # length.
    time_encoding: str = "within_day"


class STAEformerBackbone(nn.Module):
    """Native-scale STAEformer forecaster with internal standardization."""

    requires_origins = True

    def __init__(self, config: STAEformerBackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.core = _OfficialSTAEformer(
            num_nodes=config.num_stations,
            in_steps=config.history_steps,
            out_steps=config.horizon_steps,
            steps_per_day=config.steps_per_day,
            input_dim=config.input_dim + 2,
            output_dim=config.input_dim,
            input_embedding_dim=config.input_embedding_dim,
            tod_embedding_dim=config.tod_embedding_dim,
            dow_embedding_dim=config.dow_embedding_dim,
            spatial_embedding_dim=0,
            adaptive_embedding_dim=config.adaptive_embedding_dim,
            feed_forward_dim=config.feed_forward_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
            use_mixed_proj=True,
        )
        self.register_buffer("mean", torch.zeros(1, 1, 1, config.input_dim))
        self.register_buffer("std", torch.ones(1, 1, 1, config.input_dim))
        self.register_buffer("tod", torch.zeros(0))
        self.register_buffer("dow", torch.zeros(0))

    def set_standardization(
        self,
        mean: torch.Tensor | list[float],
        std: torch.Tensor | list[float],
    ) -> None:
        mean = torch.as_tensor(mean, dtype=torch.float32).view(1, 1, 1, -1)
        std = (
            torch.as_tensor(std, dtype=torch.float32)
            .view(1, 1, 1, -1)
            .clamp_min(1e-6)
        )
        self.mean.copy_(mean)
        self.std.copy_(std)

    def set_time_keys(self, time_keys: np.ndarray) -> None:
        keys = np.asarray(time_keys)
        if keys.ndim != 2 or keys.shape[1] != 2:
            raise ValueError("time_keys must have shape [time, 2]")
        if self.config.time_encoding == "panel_global":
            slots = keys[:, 1].astype(np.float32)
        else:
            within_day = np.zeros(len(keys), dtype=np.float32)
            starts = np.flatnonzero(np.r_[True, keys[1:, 0] != keys[:-1, 0]])
            bounds = np.append(starts, len(keys))
            for start, end in zip(bounds[:-1], bounds[1:]):
                within_day[start:end] = np.arange(end - start, dtype=np.float32)
            slots = within_day
        if float(slots.max()) >= self.config.steps_per_day:
            raise ValueError(
                f"within-day slot index {float(slots.max())} exceeds "
                f"steps_per_day {self.config.steps_per_day}"
            )
        weekdays = np.asarray(
            [self._weekday(int(date_value)) for date_value in keys[:, 0]],
            dtype=np.float32,
        )
        tod = torch.from_numpy(slots / float(self.config.steps_per_day))
        self.register_buffer("tod", tod.to(self.mean.device))
        self.register_buffer(
            "dow",
            torch.from_numpy(weekdays).to(self.mean.device),
        )

    @staticmethod
    def _weekday(date_value: int) -> int:
        try:
            return dt.datetime.strptime(str(date_value), "%Y%m%d").weekday()
        except ValueError:
            return int(date_value) % 7

    def _time_channels(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if origins is None:
            raise ValueError(
                "STAEformerBackbone.forward requires the window origins"
            )
        batch, steps, stations, _ = history.shape
        index = origins.view(batch, 1).long() + torch.arange(
            steps,
            device=history.device,
        ).view(1, steps)
        tod = self.tod.to(history.device)[index]
        dow = self.dow.to(history.device)[index]
        expand = (batch, steps, stations, 1)
        return (
            tod.view(batch, steps, 1, 1).expand(expand),
            dow.view(batch, steps, 1, 1).expand(expand),
        )

    def forward_standardized(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scaled = (history - self.mean) / self.std
        tod, dow = self._time_channels(history, origins)
        features = torch.cat(
            [scaled[..., 0:1], tod, dow, scaled[..., 1:2]],
            dim=-1,
        )
        return self.core(features)

    def forward(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prediction = (
            self.forward_standardized(history, origins) * self.std + self.mean
        )
        return {"prediction": prediction}


def save_staeformer(
    path: Path,
    model: STAEformerBackbone,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically checkpoint the adapter and its repaired time buffers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        torch.save(
            {
                "type": "staeformer",
                "config": asdict(model.config),
                "model_state": model.state_dict(),
                "metadata": metadata or {},
            },
            temporary,
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_staeformer(
    path: Path,
    *,
    device: torch.device,
) -> tuple[STAEformerBackbone, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    model = build_staeformer(checkpoint["config"], checkpoint["model_state"], device)
    return model, dict(checkpoint.get("metadata", {}))


def build_staeformer(
    config_dict: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
) -> STAEformerBackbone:
    model = STAEformerBackbone(STAEformerBackboneConfig(**config_dict))
    for name in ("tod", "dow"):
        if name in state_dict:
            model.register_buffer(name, torch.zeros_like(state_dict[name]))
    model = model.to(device)
    model.load_state_dict(state_dict)
    return model
