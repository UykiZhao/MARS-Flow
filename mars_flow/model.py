from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .backbone import extract_prediction, freeze


@dataclass(frozen=True)
class MARSFlowConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    hidden_dim: int = 128
    station_feature_dim: int = 7
    context_feature_dim: int = 16
    residual_bound: float = 7.5
    correction_mode: str = "bounded_residual"
    fixed_gate: float = 0.075
    gate_init_bias: float = -5.0


class MARSFlow(nn.Module):
    """Frozen-backbone station-flow forecasting with bounded residual correction."""

    _MODES = {
        "bounded_residual",
        "gated_residual",
        "fixed_gate",
        "context_forecast",
    }

    def __init__(
        self,
        config: MARSFlowConfig,
        backbone: nn.Module,
        station_features: np.ndarray | torch.Tensor,
    ) -> None:
        super().__init__()
        if config.correction_mode not in self._MODES:
            raise ValueError(
                f"correction_mode must be one of {sorted(self._MODES)}, "
                f"got {config.correction_mode!r}"
            )
        if config.residual_bound <= 0:
            raise ValueError("residual_bound must be positive")
        self.config = config
        self.backbone = freeze(backbone)

        features = torch.as_tensor(station_features, dtype=torch.float32)
        expected = (config.num_stations, config.station_feature_dim)
        if tuple(features.shape) != expected:
            raise ValueError(
                f"station_features must have shape {expected}, got {tuple(features.shape)}"
            )
        self.register_buffer("station_features", features)

        history_width = config.history_steps * config.input_dim
        self.history_encoder = nn.Sequential(
            nn.Linear(history_width, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
        )
        self.station_encoder = nn.Linear(
            config.station_feature_dim,
            config.hidden_dim,
        )
        self.context_encoder = (
            nn.Linear(config.context_feature_dim, config.hidden_dim)
            if config.context_feature_dim > 0
            else None
        )
        self.horizon_embedding = nn.Embedding(
            config.horizon_steps,
            config.hidden_dim,
        )
        self.residual_head = nn.Linear(config.hidden_dim, config.input_dim)
        self.context_forecast_head = nn.Linear(
            config.hidden_dim,
            config.input_dim,
        )
        self.gate_head = nn.Linear(config.hidden_dim, config.input_dim)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, config.gate_init_bias)

    def train(self, mode: bool = True) -> MARSFlow:
        super().train(mode)
        self.backbone.eval()
        return self

    def _history_context(self, history: torch.Tensor) -> torch.Tensor:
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
        flattened = history.permute(0, 2, 1, 3).reshape(
            batch,
            stations,
            steps * features,
        )
        return self.history_encoder(flattened)

    def _combined_context(
        self,
        history: torch.Tensor,
        context_features: torch.Tensor | None,
    ) -> torch.Tensor:
        history_context = self._history_context(history)
        station_context = self.station_encoder(
            self.station_features.to(device=history.device, dtype=history.dtype)
        )
        horizon_ids = torch.arange(
            self.config.horizon_steps,
            device=history.device,
        )
        horizon_context = self.horizon_embedding(horizon_ids)
        combined = (
            history_context.unsqueeze(1)
            + station_context.view(
                1,
                1,
                self.config.num_stations,
                self.config.hidden_dim,
            )
            + horizon_context.view(
                1,
                self.config.horizon_steps,
                1,
                self.config.hidden_dim,
            )
        )
        if self.context_encoder is not None:
            if context_features is None:
                raise ValueError("context_features are required by this configuration")
            expected = (
                history.shape[0],
                self.config.horizon_steps,
                self.config.num_stations,
                self.config.context_feature_dim,
            )
            if tuple(context_features.shape) != expected:
                raise ValueError(
                    f"context_features must have shape {expected}, "
                    f"got {tuple(context_features.shape)}"
                )
            combined = combined + self.context_encoder(
                context_features.to(device=history.device, dtype=history.dtype)
            )
        return combined

    def forward(
        self,
        history: torch.Tensor,
        context_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            backbone_prediction = extract_prediction(self.backbone(history)).detach()

        context = self._combined_context(history, context_features)
        bounded_residual = torch.tanh(self.residual_head(context)) * float(
            self.config.residual_bound
        )

        if self.config.correction_mode == "context_forecast":
            prediction = torch.nn.functional.softplus(
                self.context_forecast_head(context)
            )
            correction = prediction - backbone_prediction
            gate = torch.ones_like(correction)
        else:
            if self.config.correction_mode == "gated_residual":
                gate = torch.sigmoid(self.gate_head(context))
            elif self.config.correction_mode == "fixed_gate":
                gate = torch.full_like(
                    bounded_residual,
                    float(self.config.fixed_gate),
                )
            else:
                gate = torch.ones_like(bounded_residual)
            correction = gate * bounded_residual
            prediction = (backbone_prediction + correction).clamp_min(0.0)

        return {
            "prediction": prediction,
            "backbone_prediction": backbone_prediction,
            "bounded_residual": bounded_residual,
            "gate": gate,
            "correction": correction,
            "station_features": self.station_features.to(
                device=history.device,
                dtype=history.dtype,
            ),
        }
