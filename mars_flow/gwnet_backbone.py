"""Graph WaveNet backbone adapter.

Wraps the official Graph WaveNet source (``third_party/Graph-WaveNet``,
nnzhan/Graph-WaveNet, IJCAI 2019) behind the repository's frozen-backbone
contract: forward takes a history tensor of shape ``[batch, history, station,
feature]`` on the native passenger-count scale and returns ``{"prediction":
[batch, horizon, station, feature]}`` on the same scale. Standardization with
training-set statistics happens inside the wrapper.

The official model emits ``out_dim`` channels for a single target series; this
adapter sets ``out_dim = horizon_steps * input_dim`` and reshapes the output
``[B, horizon*feature, N, 1]`` to ``[B, horizon, N, feature]`` (horizon-major
ordering), so both in/out channels are forecast directly.

Predefined graph: HZMetro publishes no sensor adjacency, but
``data/raw/HZMetro/stationInfo.csv`` lists each station's physical line
neighbours (``neighbour`` column; lon/lat are empty, so a Gaussian kernel over
coordinates is not an option). The adapter builds a symmetrized binary
adjacency from that topology and applies the official ``doubletransition``
normalization (row-normalized A and A.T), then keeps the official adaptive
adjacency on top (``addaptadj=True``, SVD-initialized from the forward
transition matrix, the official non-random default).
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GWNET_FILE = _REPO_ROOT / "third_party" / "Graph-WaveNet" / "model.py"
_spec = importlib.util.spec_from_file_location("gwnet_official_model", _GWNET_FILE)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load official Graph WaveNet from {_GWNET_FILE}")
_module = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("gwnet_official_model", _module)
_spec.loader.exec_module(_module)
_OfficialGWNet = _module.gwnet


@dataclass(frozen=True)
class GWNetBackboneConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    dropout: float = 0.3
    residual_channels: int = 32
    dilation_channels: int = 32
    skip_channels: int = 256
    end_channels: int = 512
    kernel_size: int = 2
    blocks: int = 4
    layers: int = 2
    adjacency_path: str = "data/raw/HZMetro/stationInfo.csv"


def _asymmetric_transition(adjacency: np.ndarray) -> np.ndarray:
    """Row-normalized transition matrix D^-1 A (official ``asym_adj``)."""
    rowsum = adjacency.sum(axis=1, keepdims=True)
    return (adjacency / np.where(rowsum == 0.0, 1.0, rowsum)).astype(np.float32)


def line_topology_adjacency(
    station_info_path: Path,
    num_stations: int,
) -> np.ndarray:
    """Symmetrized binary adjacency from the released line topology.

    Station rows are matched to the panel's station axis by sorting the CSV
    ``stationID`` values, the same ordering ``prepare_flow_csv`` produces.
    Neighbours without their own row (station 54 is referenced by stations
    53/55 but absent from the panel) are dropped as dangling edges.
    """
    rows: list[tuple[int, list[int]]] = []
    with Path(station_info_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            station = int(row["stationID"])
            neighbours = [int(value) for value in ast.literal_eval(row["neighbour"])]
            rows.append((station, neighbours))
    station_ids = sorted(station for station, _ in rows)
    if len(station_ids) != num_stations:
        raise ValueError(
            f"{station_info_path} covers {len(station_ids)} stations, "
            f"expected {num_stations}"
        )
    known = set(station_ids)
    position = {station: index for index, station in enumerate(station_ids)}
    adjacency = np.zeros((num_stations, num_stations), dtype=np.float32)
    for station, neighbours in rows:
        for other in neighbours:
            if other not in known:
                continue
            adjacency[position[station], position[other]] = 1.0
            adjacency[position[other], position[station]] = 1.0
    return adjacency


def line_topology_supports(
    station_info_path: Path,
    num_stations: int,
) -> list[torch.Tensor]:
    """Build official ``doubletransition`` supports from the line graph."""
    adjacency = line_topology_adjacency(station_info_path, num_stations)
    return [
        torch.from_numpy(_asymmetric_transition(adjacency)),
        torch.from_numpy(_asymmetric_transition(adjacency.T)),
    ]


class GWNetBackbone(nn.Module):
    """Native-scale Graph WaveNet forecaster with internal standardization."""

    def __init__(self, config: GWNetBackboneConfig) -> None:
        super().__init__()
        self.config = config
        supports = line_topology_supports(
            _REPO_ROOT / config.adjacency_path,
            config.num_stations,
        )
        # Official default (randomadj disabled): SVD-initialize the adaptive
        # adjacency embedding from the forward transition matrix.
        self.core = _OfficialGWNet(
            torch.device("cpu"),
            config.num_stations,
            dropout=config.dropout,
            supports=supports,
            gcn_bool=True,
            addaptadj=True,
            aptinit=supports[0],
            in_dim=config.input_dim,
            out_dim=config.horizon_steps * config.input_dim,
            residual_channels=config.residual_channels,
            dilation_channels=config.dilation_channels,
            skip_channels=config.skip_channels,
            end_channels=config.end_channels,
            kernel_size=config.kernel_size,
            blocks=config.blocks,
            layers=config.layers,
        )
        self._upgrade_conv1d_layers()
        self.register_buffer("mean", torch.zeros(1, 1, 1, config.input_dim))
        self.register_buffer("std", torch.ones(1, 1, 1, config.input_dim))

    def _upgrade_conv1d_layers(self) -> None:
        # The official code declares gate/residual/skip convolutions as
        # nn.Conv1d with (1, k) kernels and 4-D weights, which torch 2.x
        # rejects on 4-D activations. Swap each for the equivalent nn.Conv2d
        # (identical weight/bias tensors and state_dict keys).
        for module_list in (
            self.core.gate_convs,
            self.core.residual_convs,
            self.core.skip_convs,
        ):
            for index, layer in enumerate(module_list):
                if not isinstance(layer, nn.Conv1d):
                    continue
                kernel_size = tuple(layer.kernel_size)
                if len(kernel_size) == 1:
                    kernel_size = (1, kernel_size[0])
                dilation = tuple(layer.dilation)
                if len(dilation) == 1:
                    dilation = (1, dilation[0])
                replacement = nn.Conv2d(
                    layer.in_channels,
                    layer.out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    bias=layer.bias is not None,
                )
                with torch.no_grad():
                    replacement.weight.copy_(
                        layer.weight.reshape(replacement.weight.shape)
                    )
                    if layer.bias is not None:
                        replacement.bias.copy_(layer.bias)
                module_list[index] = replacement

    def _apply(self, fn, recurse=True):
        # The official module keeps ``supports`` as a plain list of tensors,
        # which Module._apply does not move between devices.
        module = super()._apply(fn, recurse)
        if module.core.supports is not None:
            module.core.supports = [fn(support) for support in module.core.supports]
        return module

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
        core_input = scaled.permute(0, 3, 2, 1)
        output = self.core(core_input)
        if output.size(-1) != 1:
            raise ValueError(
                f"unexpected Graph WaveNet output time width {output.size(-1)}"
            )
        prediction = output.squeeze(-1).view(
            batch,
            self.config.horizon_steps,
            self.config.input_dim,
            self.config.num_stations,
        )
        return prediction.permute(0, 1, 3, 2)

    def forward(
        self,
        history: torch.Tensor,
        origins: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prediction = self.forward_standardized(history) * self.std + self.mean
        return {"prediction": prediction}


def save_gwnet(
    path: Path,
    model: GWNetBackbone,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "gwnet",
            "config": asdict(model.config),
            "model_state": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_gwnet(
    path: Path,
    *,
    device: torch.device,
) -> tuple[GWNetBackbone, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = GWNetBackboneConfig(**checkpoint["config"])
    model = GWNetBackbone(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, dict(checkpoint.get("metadata", {}))
