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
    bound_scope: str = "global"
    bound_envelope: float = 2.0
    history_encoder_type: str = "mlp"
    neighbor_k: int = 0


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

        features = torch.as_tensor(station_features, dtype=torch.float32).clone()
        expected = (config.num_stations, config.station_feature_dim)
        if tuple(features.shape) != expected:
            raise ValueError(
                f"station_features must have shape {expected}, got {tuple(features.shape)}"
            )
        self.register_buffer("station_features", features)

        if config.bound_scope not in {"global", "station", "horizon", "station_horizon"}:
            raise ValueError(
                f"bound_scope must be one of global/station/horizon/station_horizon, "
                f"got {config.bound_scope!r}"
            )
        if config.history_encoder_type not in {"mlp", "gru"}:
            raise ValueError(
                f"history_encoder_type must be 'mlp' or 'gru', "
                f"got {config.history_encoder_type!r}"
            )
        if config.neighbor_k < 0:
            raise ValueError("neighbor_k must be non-negative")
        if config.bound_envelope < 1.0:
            raise ValueError("bound_envelope must be at least 1")

        history_width = config.history_steps * config.input_dim
        if config.history_encoder_type == "gru":
            self.history_encoder = None
            self.history_gru = nn.GRU(
                config.input_dim,
                config.hidden_dim // 2,
                batch_first=True,
            )
            self.history_gru_out = nn.Linear(
                config.hidden_dim // 2,
                config.hidden_dim,
            )
        else:
            self.history_encoder = nn.Sequential(
                nn.Linear(history_width, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
            )
        self.neighbor_encoder = (
            nn.Linear(history_width, config.hidden_dim)
            if config.neighbor_k > 0
            else None
        )
        if self.neighbor_encoder is not None:
            self.register_buffer(
                "neighbor_weights",
                torch.zeros(config.num_stations, config.num_stations),
            )
        if config.bound_scope == "global":
            self.bound_raw = None
        else:
            raw_shape = {
                "station": (config.num_stations,),
                "horizon": (config.horizon_steps,),
                "station_horizon": (config.num_stations, config.horizon_steps),
            }[config.bound_scope]
            self.bound_raw = nn.Parameter(torch.zeros(raw_shape))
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
        if self.config.history_encoder_type == "gru":
            sequence = flattened.view(
                batch * stations,
                steps,
                features,
            )
            output, _ = self.history_gru(sequence)
            encoded = self.history_gru_out(output[:, -1])
            return encoded.view(batch, stations, -1)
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
        if self.neighbor_encoder is not None:
            neighbor_history = torch.einsum(
                "wn,btnf->btwf",
                self.neighbor_weights.to(
                    device=history.device,
                    dtype=history.dtype,
                ),
                history,
            )
            neighbor_flat = neighbor_history.permute(0, 2, 1, 3).reshape(
                history.shape[0],
                self.config.num_stations,
                self.config.history_steps * self.config.input_dim,
            )
            combined = combined + self.neighbor_encoder(neighbor_flat).unsqueeze(1)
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

    def set_neighbor_weights(
        self,
        weights: np.ndarray | torch.Tensor,
    ) -> None:
        if self.neighbor_encoder is None:
            raise ValueError("neighbor weights require neighbor_k > 0")
        value = torch.as_tensor(weights, dtype=torch.float32)
        expected = (self.config.num_stations, self.config.num_stations)
        if tuple(value.shape) != expected:
            raise ValueError(
                f"neighbor weights must have shape {expected}, got {tuple(value.shape)}"
            )
        self.neighbor_weights.copy_(value.to(self.neighbor_weights.device))

    def current_bound(self) -> torch.Tensor:
        base = float(self.config.residual_bound)
        if self.bound_raw is None:
            device = self.residual_head.weight.device
            return torch.full((1, 1, 1, 1), base, device=device)
        bound = (
            base
            * float(self.config.bound_envelope)
            * torch.sigmoid(self.bound_raw)
        )
        if self.config.bound_scope == "station":
            return bound.view(1, 1, self.config.num_stations, 1)
        if self.config.bound_scope == "horizon":
            return bound.view(1, self.config.horizon_steps, 1, 1)
        return bound.permute(1, 0).view(
            1,
            self.config.horizon_steps,
            self.config.num_stations,
            1,
        )

    def forward(
        self,
        history: torch.Tensor,
        context_features: torch.Tensor | None = None,
        origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            backbone_prediction = extract_prediction(
                self.backbone(history, origins)
            ).detach()

        context = self._combined_context(history, context_features)
        bounded_residual = (
            torch.tanh(self.residual_head(context)) * self.current_bound()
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
