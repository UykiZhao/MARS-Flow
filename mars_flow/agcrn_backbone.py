"""AGCRN backbone adapter.

Wraps the official AGCRN source (``third_party/AGCRN``, LeiBAI/AGCRN) behind
the repository's frozen-backbone contract: forward takes a history tensor of
shape ``[batch, history, station, feature]`` on the native passenger-count
scale and returns ``{"prediction": [batch, horizon, station, feature]}`` on
the same scale. Standardization with training-set statistics happens inside
the wrapper, mirroring how the paper's compatibility adapter is described.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

_AGCRN_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "AGCRN"
if str(_AGCRN_ROOT) not in sys.path:
    sys.path.insert(0, str(_AGCRN_ROOT))

from model.AGCRN import AGCRN as _OfficialAGCRN  # noqa: E402

from .backbone import StationGRU, StationGRUConfig  # noqa: E402


@dataclass(frozen=True)
class AGCRNBackboneConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    hidden_dim: int = 64
    layers: int = 2
    cheb_k: int = 2
    embed_dim: int = 10


class AGCRNBackbone(nn.Module):
    """Native-scale AGCRN forecaster with internal standardization."""

    def __init__(self, config: AGCRNBackboneConfig) -> None:
        super().__init__()
        self.config = config
        args = SimpleNamespace(
            num_nodes=config.num_stations,
            input_dim=config.input_dim,
            output_dim=config.input_dim,
            horizon=config.horizon_steps,
            num_layers=config.layers,
            rnn_units=config.hidden_dim,
            cheb_k=config.cheb_k,
            embed_dim=config.embed_dim,
            default_graph=True,
        )
        self.core = _OfficialAGCRN(args)
        # The official source leaves AGCN weight/bias pools uninitialized;
        # Run.py initializes every parameter this way. Without it the pools
        # hold uninitialized memory and training goes NaN within one epoch.
        for parameter in self.core.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)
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
        scaled = (history - self.mean) / self.std
        return self.core(scaled, None)

    def forward(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prediction = self.forward_standardized(history) * self.std + self.mean
        return {"prediction": prediction}


def save_agcrn(
    path: Path,
    model: AGCRNBackbone,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "agcrn",
            "config": asdict(model.config),
            "model_state": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_agcrn(
    path: Path,
    *,
    device: torch.device,
) -> tuple[AGCRNBackbone, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = AGCRNBackboneConfig(**checkpoint["config"])
    model = AGCRNBackbone(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, dict(checkpoint.get("metadata", {}))


def build_backbone(
    config_dict: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
) -> nn.Module:
    """Rebuild a stored backbone from its config dict.

    AGCRN checkpoints are recognized by their AGCRN-only config keys;
    everything else falls back to the reference StationGRU.
    """
    if "steps_per_day" in config_dict:
        from .staeformer_backbone import build_staeformer

        return build_staeformer(config_dict, state_dict, device)
    if "propalpha" in config_dict:
        from .mtgnn_backbone import MTGNNBackbone, MTGNNBackboneConfig

        model = MTGNNBackbone(MTGNNBackboneConfig(**config_dict)).to(device)
        model.load_state_dict(state_dict)
        return model
    if "skip_channels" in config_dict and "blocks" in config_dict:
        from .gwnet_backbone import GWNetBackbone, GWNetBackboneConfig

        model = GWNetBackbone(GWNetBackboneConfig(**config_dict)).to(device)
        model.load_state_dict(state_dict)
        return model
    if "adjacency_path" in config_dict:
        from .stgcn_backbone import STGCNBackbone, STGCNBackboneConfig

        model = STGCNBackbone(STGCNBackboneConfig(**config_dict)).to(device)
        model.load_state_dict(state_dict)
        return model
    if "cheb_k" in config_dict or "embed_dim" in config_dict:
        model: nn.Module = AGCRNBackbone(
            AGCRNBackboneConfig(**config_dict)
        ).to(device)
    else:
        model = StationGRU(StationGRUConfig(**config_dict)).to(device)
    model.load_state_dict(state_dict)
    return model
