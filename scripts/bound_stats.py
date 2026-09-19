"""Learned per-station bound statistics from released checkpoints.

For the per-station-bound variant checkpoints (weak GRU tier and AGCRN
tier), computes from the stored bound parameters:

* the mean learned bound as a share of the 2*tau hard envelope,
* the share of stations whose learned bound exceeds the global tau,
* the Pearson correlation of the mean AGCRN-tier bound vector with the
  training-period entry means.

Writes ``outputs/bound_stats.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.data import load_prepared_data
from mars_flow.utils import load_config, resolve_path, save_json


def _bound_vector(path: Path) -> tuple[np.ndarray, float, float]:
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["model_state"]
    config = checkpoint["model_config"]
    tau = float(config["residual_bound"])
    envelope = float(config.get("bound_envelope", 2.0))
    raw = None
    for key, value in state.items():
        if key == "bound_raw" and value.numel() > 1:
            raw = value.reshape(-1)
            break
    if raw is None:
        raise KeyError(f"no per-unit bound parameter found in {path}")
    bound = tau * envelope * torch.sigmoid(raw.float())
    return bound.numpy(), tau, envelope


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/agcrn_shanghai.yaml"))
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    data = load_prepared_data(
        resolve_path(repository_root, config["data"]["prepared_path"])
    )
    history_steps = int(config["model"]["history_steps"])
    horizon_steps = int(config["model"]["horizon_steps"])
    from mars_flow.data import chronological_splits

    n_all = len(data.values) - history_steps - horizon_steps + 1
    train_slice, _, _ = chronological_splits(
        n_all, train_ratio=0.7, validation_ratio=0.1, horizon_steps=3
    )
    train_stop = int(train_slice.stop) + history_steps + horizon_steps - 1
    entry_mean = data.values[:train_stop, :, 0].mean(axis=0)

    report: dict[str, object] = {}
    for label, pattern, seeds in [
        ("shanghai_probe", "checkpoints/mars_flow_station_bound_grush_seed{}.pt", [2, 3, 4, 5]),
        ("shanghai_agcrn", "checkpoints/mars_flow_station_bound_shanghai_seed{}.pt", [1, 2, 3, 4, 5]),
    ]:
        vectors = []
        taus = []
        envelopes = []
        for seed in seeds:
            path = resolve_path(repository_root, Path(pattern.format(seed)))
            if not path.exists():
                continue
            vector, tau, envelope = _bound_vector(path)
            vectors.append(vector)
            taus.append(tau)
            envelopes.append(envelope)
        if not vectors:
            continue
        stacked = np.stack(vectors)
        mean_vector = stacked.mean(axis=0)
        tau = float(np.mean(taus))
        envelope = float(np.mean(envelopes))
        report[label] = {
            "seeds": seeds[: len(vectors)],
            "tau": tau,
            "envelope": envelope,
            "bound_mean": float(mean_vector.mean()),
            "bound_mean_share_of_envelope": float(
                mean_vector.mean() / (tau * envelope)
            ),
            "share_stations_above_tau": float((mean_vector > tau).mean()),
            "pearson_vs_training_entry_mean": float(
                np.corrcoef(mean_vector, entry_mean[: len(mean_vector)])[0, 1]
            ),
        }
        print(label, {k: round(v, 4) for k, v in report[label].items()
              if isinstance(v, float)}, flush=True)

    save_json(resolve_path(repository_root, "outputs/bound_stats.json"), report)
    print("saved bound stats to outputs/bound_stats.json")
    return report


if __name__ == "__main__":
    main()
