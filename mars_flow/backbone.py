from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def extract_prediction(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if "prediction" not in output:
        raise KeyError("backbone output must contain a 'prediction' tensor")
    return output["prediction"]


def freeze(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    module.eval()
    return module


@dataclass(frozen=True)
class StationGRUConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    hidden_dim: int = 64
    layers: int = 2


class StationGRU(nn.Module):
    """A small reference backbone used by the runnable example pipeline.

    MARS-Flow itself accepts any frozen backbone whose output is either a tensor
    or a mapping containing ``prediction`` with shape ``[B, H, N, F]``.
    """

    def __init__(self, config: StationGRUConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.GRU(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.layers,
            batch_first=True,
        )
        self.head = nn.Linear(
            config.hidden_dim,
            config.horizon_steps * config.input_dim,
        )

    def forward(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if history.ndim != 4:
            raise ValueError("history must have shape [batch, time, station, feature]")
        batch, steps, stations, features = history.shape
        expected = (
            self.config.history_steps,
            self.config.num_stations,
            self.config.input_dim,
        )
        if (steps, stations, features) != expected:
            raise ValueError(
                "history shape mismatch: expected "
                f"[B, {expected[0]}, {expected[1]}, {expected[2]}], "
                f"got {tuple(history.shape)}"
            )
        sequence = history.permute(0, 2, 1, 3).reshape(
            batch * stations,
            steps,
            features,
        )
        _, hidden = self.encoder(sequence)
        encoded = hidden[-1]
        prediction = self.head(encoded).view(
            batch,
            stations,
            self.config.horizon_steps,
            self.config.input_dim,
        )
        prediction = prediction.permute(0, 2, 1, 3)
        return {"prediction": F.softplus(prediction)}


def build_backbone(
    config_dict: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
) -> nn.Module:
    """Rebuild a backbone without importing optional adapters for StationGRU."""
    station_gru_only = not (
        "steps_per_day" in config_dict
        or "propalpha" in config_dict
        or ("skip_channels" in config_dict and "blocks" in config_dict)
        or "adjacency_path" in config_dict
        or "cheb_k" in config_dict
        or "embed_dim" in config_dict
    )
    if station_gru_only:
        model = StationGRU(StationGRUConfig(**config_dict)).to(device)
        model.load_state_dict(state_dict)
        return model

    from .agcrn_backbone import build_backbone as build_adapted_backbone

    return build_adapted_backbone(config_dict, state_dict, device)


class StandardizedBackbone(nn.Module):
    """Adapt a backbone trained on standardized flow values to native counts."""

    def __init__(
        self,
        model: nn.Module,
        mean: list[float] | torch.Tensor,
        std: list[float] | torch.Tensor,
    ) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean",
            torch.as_tensor(mean, dtype=torch.float32).view(1, 1, 1, -1),
        )
        self.register_buffer(
            "std",
            torch.as_tensor(std, dtype=torch.float32).view(1, 1, 1, -1),
        )

    def forward(self, history: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = self.mean.to(device=history.device, dtype=history.dtype)
        std = self.std.to(device=history.device, dtype=history.dtype).clamp_min(1e-6)
        scaled = (history - mean) / std
        prediction = extract_prediction(self.model(scaled))
        return {"prediction": prediction * std + mean}


def save_station_gru(
    path: Path,
    model: StationGRU,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.config),
            "model_state": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_station_gru(
    path: Path,
    *,
    device: torch.device,
) -> tuple[StationGRU, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = StationGRUConfig(**checkpoint["config"])
    model = StationGRU(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, dict(checkpoint.get("metadata", {}))
