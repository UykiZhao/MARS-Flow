from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from mars_flow.backbone import (
    StationGRU,
    StationGRUConfig,
    extract_prediction,
    save_station_gru,
)
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.metrics import flow_metrics
from mars_flow.utils import (
    load_config,
    resolve_path,
    save_json,
    select_device,
    set_seed,
)


def _evaluate(
    model: StationGRU,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for history, target in loader:
            prediction = extract_prediction(model(history.to(device)))
            predictions.append(prediction.cpu().numpy())
            targets.append(target.numpy())
    return flow_metrics(np.concatenate(predictions), np.concatenate(targets))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the reference station-flow backbone.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/mars_flow.yaml"),
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    set_seed(int(config.get("seed", 1)))
    device = select_device(str(config.get("device", "auto")))

    data_config = config["data"]
    model_config = config["model"]
    backbone_config = config["backbone"]
    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    train_loader, validation_loader, test_loader, _ = make_loaders(
        data.values,
        history_steps=int(model_config["history_steps"]),
        horizon_steps=int(model_config["horizon_steps"]),
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
    )

    specification = StationGRUConfig(
        num_stations=data.values.shape[1],
        history_steps=int(model_config["history_steps"]),
        horizon_steps=int(model_config["horizon_steps"]),
        input_dim=data.values.shape[-1],
        hidden_dim=int(backbone_config["hidden_dim"]),
        layers=int(backbone_config.get("layers", 2)),
    )
    model = StationGRU(specification).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(backbone_config["learning_rate"]),
        weight_decay=float(backbone_config["weight_decay"]),
    )

    best_state = copy.deepcopy(model.state_dict())
    best_metrics = _evaluate(model, validation_loader, device)
    history: list[dict[str, float | int]] = []
    for epoch in range(1, int(backbone_config["epochs"]) + 1):
        model.train()
        losses: list[float] = []
        for history_values, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = extract_prediction(model(history_values.to(device)))
            loss = F.smooth_l1_loss(prediction, target.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = _evaluate(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "validation_station_score": validation["station_score"],
            }
        )
        if validation["station_score"] < best_metrics["station_score"]:
            best_metrics = validation
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_metrics = _evaluate(model, test_loader, device)
    result: dict[str, object] = {
        "validation_metrics": best_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    checkpoint_path = resolve_path(repository_root, backbone_config["checkpoint"])
    save_station_gru(checkpoint_path, model, metadata=result)
    save_json(checkpoint_path.with_suffix(".metrics.json"), result)
    print(f"saved backbone checkpoint to {checkpoint_path}")
    return result


if __name__ == "__main__":
    main()
