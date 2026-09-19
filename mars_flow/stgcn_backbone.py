"""STGCN backbone adapter.

Wraps the public PyTorch port of STGCN (``third_party/STGCN-PyTorch``,
FelixOpolka/STGCN-PyTorch at 846d511; the IJCAI 2018 reference
implementation is TensorFlow) behind the repository's frozen-backbone
contract: forward takes a history tensor of shape ``[batch, history,
station, feature]`` on the native passenger-count scale and returns
``{"prediction": [batch, horizon, station, feature]}`` on the same scale.
Standardization with training-set statistics happens inside the wrapper.

The port's fully-connected head emits ``horizon_steps * input_dim`` values
per station, which this adapter reshapes to ``[B, horizon, station,
feature]`` so both in/out channels are forecast directly. The graph is the
line topology from the released station metadata (same source as the Graph
WaveNet supports) with self-loops and symmetric normalization,
``D^{-1/2} (A + I) D^{-1/2}``, the normalization the port expects.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from mars_flow.gwnet_backbone import line_topology_adjacency

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STGCN_FILE = _REPO_ROOT / "third_party" / "STGCN-PyTorch" / "stgcn.py"
_spec = importlib.util.spec_from_file_location("stgcn_port", _STGCN_FILE)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load the STGCN port from {_STGCN_FILE}")
_module = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("stgcn_port", _module)
_spec.loader.exec_module(_module)
_PortSTGCN = _module.STGCN


@dataclass(frozen=True)
class STGCNBackboneConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    dropout: float = 0.0
    adjacency_path: str = "data/raw/MetroFlow/stationInfo.csv"


def normalized_adjacency_with_self_loops(adjacency: np.ndarray) -> np.ndarray:
    """Symmetric D^{-1/2} (A + I) D^{-1/2} normalization (the port's A_hat)."""
    with_self_loops = adjacency + np.eye(adjacency.shape[0], dtype=np.float32)
    degree = with_self_loops.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(np.where(degree == 0.0, 1.0, degree))
    scaled = inv_sqrt[:, None] * with_self_loops * inv_sqrt[None, :]
    return scaled.astype(np.float32)


class STGCNBackbone(nn.Module):
    """Native-scale STGCN forecaster with internal standardization."""

    def __init__(self, config: STGCNBackboneConfig) -> None:
        super().__init__()
        self.config = config
        adjacency = line_topology_adjacency(
            _REPO_ROOT / config.adjacency_path, config.num_stations
        )
        a_hat = normalized_adjacency_with_self_loops(adjacency)
        self.register_buffer("a_hat", torch.from_numpy(a_hat))
        self.core = _PortSTGCN(
            num_nodes=config.num_stations,
            num_features=config.input_dim,
            num_timesteps_input=config.history_steps,
            num_timesteps_output=config.horizon_steps * config.input_dim,
        )
        self.register_buffer("mean", torch.zeros(1, 1, 1, config.input_dim))
        self.register_buffer("std", torch.ones(1, 1, 1, config.input_dim))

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

    def forward_standardized(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = history.shape[0]
        scaled = (history - self.mean) / self.std
        # Port input layout: [batch, station, time, feature].
        output = self.core(self.a_hat, scaled.permute(0, 2, 1, 3))
        prediction = output.reshape(
            batch,
            self.config.num_stations,
            self.config.horizon_steps,
            self.config.input_dim,
        )
        return prediction.permute(0, 2, 1, 3)

    def forward(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prediction = self.forward_standardized(history) * self.std + self.mean
        return {"prediction": prediction}


def save_stgcn(
    path: Path,
    model: STGCNBackbone,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "stgcn",
            "config": asdict(model.config),
            "model_state": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_stgcn(
    path: Path,
    *,
    device: torch.device,
) -> tuple[STGCNBackbone, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = STGCNBackboneConfig(**checkpoint["config"])
    model = STGCNBackbone(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, dict(checkpoint.get("metadata", {}))
