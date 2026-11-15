"""MTGNN backbone adapter.

Wraps the official MTGNN source (``third_party/MTGNN``, nnzhan/MTGNN, KDD
2020) behind the repository's frozen-backbone contract: forward takes a
history tensor of shape ``[batch, history, station, feature]`` on the native
passenger-count scale and returns ``{"prediction": [batch, horizon, station,
feature]}`` on the same scale. Standardization with training-set statistics
happens inside the wrapper.

MTGNN learns its graph end to end (``buildA_true=True``), so no predefined
adjacency is needed and ``predefined_A`` stays unused. The official model
emits ``out_dim`` channels for a single target series; this adapter sets
``out_dim = horizon_steps * input_dim`` and reshapes the output
``[B, horizon*feature, N, 1]`` to ``[B, horizon, N, feature]`` (horizon-major
ordering), so both in/out channels are forecast directly.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MTGNN_ROOT = _REPO_ROOT / "third_party" / "MTGNN"

# net.py does ``from layer import *``; pre-register the official layer module
# under that plain name so the import resolves without putting the MTGNN
# directory (whose module names collide with Graph-WaveNet's) on sys.path.
_LAYER_FILE = _MTGNN_ROOT / "layer.py"
_layer_spec = importlib.util.spec_from_file_location("layer", _LAYER_FILE)
if _layer_spec is None or _layer_spec.loader is None:
    raise ImportError(f"cannot load official MTGNN layers from {_LAYER_FILE}")
_layer_module = importlib.util.module_from_spec(_layer_spec)
sys.modules.setdefault("layer", _layer_module)
_layer_spec.loader.exec_module(_layer_module)

_NET_FILE = _MTGNN_ROOT / "net.py"
_net_spec = importlib.util.spec_from_file_location("mtgnn_official_net", _NET_FILE)
if _net_spec is None or _net_spec.loader is None:
    raise ImportError(f"cannot load official MTGNN from {_NET_FILE}")
_net_module = importlib.util.module_from_spec(_net_spec)
sys.modules.setdefault("mtgnn_official_net", _net_module)
_net_spec.loader.exec_module(_net_module)
_OfficialGTNet = _net_module.gtnet


@dataclass(frozen=True)
class MTGNNBackboneConfig:
    num_stations: int
    history_steps: int = 12
    horizon_steps: int = 3
    input_dim: int = 2
    gcn_depth: int = 2
    dropout: float = 0.3
    subgraph_size: int = 20
    node_dim: int = 40
    dilation_exponential: int = 1
    conv_channels: int = 32
    residual_channels: int = 32
    skip_channels: int = 64
    end_channels: int = 128
    layers: int = 3
    propalpha: float = 0.05
    tanhalpha: float = 3.0


@dataclass(frozen=True)
class MTGNNSharedGraph:
    """One checkpoint-local adjacency draw for shared-graph evaluation."""

    adjacency: torch.Tensor
    sha256: str
    draw_seed: int


def _adjacency_sha256(adjacency: torch.Tensor) -> str:
    value = adjacency.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def generate_mtgnn_shared_graph(
    backbone: MTGNNBackbone,
    draw_seed: int,
) -> MTGNNSharedGraph:
    """Draw one full adjacency without mutating caller CPU/CUDA RNG states."""
    device = backbone.core.idx.device
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=cuda_devices):
        # torch.manual_seed also seeds every CUDA device; seed only the CPU and
        # the selected device so the fork restores every caller-visible state.
        torch.random.default_generator.manual_seed(int(draw_seed))
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(int(draw_seed))
        with torch.no_grad():
            adjacency = backbone.core.gc(backbone.core.idx).detach().clone()
    return MTGNNSharedGraph(
        adjacency=adjacency,
        sha256=_adjacency_sha256(adjacency),
        draw_seed=int(draw_seed),
    )


@contextmanager
def use_mtgnn_shared_graph(
    backbone: MTGNNBackbone,
    graph: MTGNNSharedGraph,
) -> Iterator[dict[str, Any]]:
    """Inject one adjacency into every core call and always restore gc.forward."""
    gc = backbone.core.gc
    expected_shape = (backbone.config.num_stations, backbone.config.num_stations)
    if tuple(graph.adjacency.shape) != expected_shape:
        raise ValueError(
            f"shared graph shape must be {expected_shape}, got "
            f"{tuple(graph.adjacency.shape)}"
        )
    if graph.adjacency.device != backbone.core.idx.device:
        raise ValueError("shared graph and MTGNN node indices must share a device")
    audit: dict[str, Any] = {
        "forward_calls": 0,
        "batch_graph_sha256": [],
        "returned_object_ids": [],
    }

    def cached_forward(idx: torch.Tensor) -> torch.Tensor:
        if not torch.equal(idx, backbone.core.idx):
            raise ValueError("shared-graph evaluation requires the full node index")
        audit["forward_calls"] += 1
        audit["batch_graph_sha256"].append(graph.sha256)
        audit["returned_object_ids"].append(id(graph.adjacency))
        return graph.adjacency

    missing = object()
    original_own_forward = gc.__dict__.get("forward", missing)
    gc.forward = cached_forward  # type: ignore[method-assign]
    try:
        yield audit
    finally:
        if original_own_forward is missing:
            del gc.__dict__["forward"]
        else:
            gc.forward = original_own_forward  # type: ignore[method-assign]


class MTGNNBackbone(nn.Module):
    """Native-scale MTGNN forecaster with internal standardization."""

    def __init__(self, config: MTGNNBackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.core = _OfficialGTNet(
            True,
            True,
            config.gcn_depth,
            config.num_stations,
            torch.device("cpu"),
            predefined_A=None,
            static_feat=None,
            dropout=config.dropout,
            subgraph_size=config.subgraph_size,
            node_dim=config.node_dim,
            dilation_exponential=config.dilation_exponential,
            conv_channels=config.conv_channels,
            residual_channels=config.residual_channels,
            skip_channels=config.skip_channels,
            end_channels=config.end_channels,
            seq_length=config.history_steps,
            in_dim=config.input_dim,
            out_dim=config.horizon_steps * config.input_dim,
            layers=config.layers,
            propalpha=config.propalpha,
            tanhalpha=config.tanhalpha,
            layer_norm_affline=True,
        )
        self.register_buffer("mean", torch.zeros(1, 1, 1, config.input_dim))
        self.register_buffer("std", torch.ones(1, 1, 1, config.input_dim))

    def _apply(self, fn, recurse=True):
        # The official module keeps ``idx`` as a plain tensor and the graph
        # constructor caches a ``device`` attribute; Module._apply moves
        # neither, so keep them consistent with the module's device here.
        module = super()._apply(fn, recurse)
        module.core.idx = fn(module.core.idx)
        module.core.gc.device = module.core.idx.device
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
                f"unexpected MTGNN output time width {output.size(-1)}"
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


def save_mtgnn(
    path: Path,
    model: MTGNNBackbone,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "type": "mtgnn",
            "config": asdict(model.config),
            "model_state": model.state_dict(),
            "metadata": metadata or {},
        },
        path,
    )


def load_mtgnn(
    path: Path,
    *,
    device: torch.device,
) -> tuple[MTGNNBackbone, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    config = MTGNNBackboneConfig(**checkpoint["config"])
    model = MTGNNBackbone(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, dict(checkpoint.get("metadata", {}))
