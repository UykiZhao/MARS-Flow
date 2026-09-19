"""OD-invariance audit for the Hangzhou analysis.

The Hangzhou configuration withholds trip-level OD records, so every
OD-derived input must be identically zero. This audit rebuilds the Hangzhou
input pipeline from the released data and configuration and checks:

* the three OD static station features (columns 4:7) are exactly zero in
  the freshly built features and in every released Hangzhou head
  checkpoint's stored tensor;
* the three OD context channels (9:12) are exactly zero at every window.

Writes ``outputs/od_invariance_hangzhou.json``.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.data import (
    load_prepared_data,
    make_loaders,
    training_observation_stop,
)
from mars_flow.features import (
    backbone_residual_reliability,
    build_context_features,
    build_station_features,
)
from mars_flow.utils import load_config, resolve_path, save_json


def main() -> dict[str, object]:
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(repository_root / "configs/agcrn_hangzhou.yaml")
    data = load_prepared_data(repository_root / "data/hz_metroflow.npz")
    history_steps = int(config["model"]["history_steps"])
    horizon_steps = int(config["model"]["horizon_steps"])
    train_loader, _, _, split_slices = make_loaders(
        data.values,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        batch_size=int(config["data"]["batch_size"]),
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        num_workers=0,
    )
    training_stop = training_observation_stop(
        split_slices[0],
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        observation_count=len(data.values),
    )
    # The Hangzhou config points data.od_path at a path that does not exist,
    # so the OD prior is None by construction.
    od_path = repository_root / str(config["data"]["od_path"])
    station_features = build_station_features(
        data.values, None, training_stop=training_stop
    )
    reliability = {
        "absolute_mean": np.zeros(
            (horizon_steps, data.values.shape[1], data.values.shape[2]),
            np.float32,
        ),
        "signed_mean": np.zeros(
            (horizon_steps, data.values.shape[1], data.values.shape[2]),
            np.float32,
        ),
    }
    context = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=history_steps,
        horizon_steps=horizon_steps,
        reliability=reliability,
    )
    report: dict[str, object] = {
        "od_path": str(config["data"]["od_path"]),
        "od_path_exists": bool(od_path.exists()),
        "station_features_od_max_abs": float(
            np.abs(station_features[:, 4:7]).max()
        ),
        "context_od_max_abs": float(np.abs(context[:, :, :, 9:12]).max()),
        "checkpoints": {},
    }
    for seed in (1, 2, 3, 4, 5):
        for pattern in (
            "checkpoints/mars_flow_agcrn_hangzhou_seed{}.pt",
            "checkpoints/mars_flow_base_hangzhou_seed{}.pt",
        ):
            path = repository_root / pattern.format(seed)
            if not path.exists():
                continue
            checkpoint = torch.load(path, map_location="cpu")
            stored = checkpoint["station_features"].cpu().numpy()
            report["checkpoints"][path.stem] = float(
                np.abs(stored[:, 4:7]).max()
            )
    passed = (
        not report["od_path_exists"]
        and report["station_features_od_max_abs"] == 0.0
        and report["context_od_max_abs"] == 0.0
        and all(v == 0.0 for v in report["checkpoints"].values())
    )
    report["invariance_confirmed"] = bool(passed)
    save_json(
        repository_root / "outputs/od_invariance_hangzhou.json", report
    )
    print(f"OD invariance confirmed: {passed}")
    return report


if __name__ == "__main__":
    main()
