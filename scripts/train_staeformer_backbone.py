from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from mars_flow.data import load_prepared_data, make_loaders, training_observation_stop
from mars_flow.metrics import flow_metrics
from mars_flow.staeformer_backbone import (
    STAEformerBackbone,
    STAEformerBackboneConfig,
    save_staeformer,
)
from mars_flow.utils import (
    load_config,
    resolve_path,
    save_json,
    select_device,
    set_seed,
)


def _evaluate(
    model: STAEformerBackbone,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            prediction = model(
                batch[0].to(device),
                batch[-1].to(device),
            )["prediction"]
            predictions.append(prediction.cpu().numpy())
            targets.append(batch[1].numpy())
    return flow_metrics(np.concatenate(predictions), np.concatenate(targets))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the STAEformer station-flow backbone (official source, "
        "within-day time-of-day and day-of-week embeddings, 3-step horizon)."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    seed = int(args.seed if args.seed is not None else config.get("seed", 1))
    set_seed(seed)
    device = select_device(str(config.get("device", "auto")))

    data_config = config["data"]
    model_config = config["model"]
    backbone_config = config["backbone"]
    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    train_loader, validation_loader, test_loader, split_slices = make_loaders(
        data.values,
        history_steps=int(model_config["history_steps"]),
        horizon_steps=int(model_config["horizon_steps"]),
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        return_index=True,
    )

    time_encoding = str(backbone_config.get("time_encoding", "within_day"))
    if time_encoding == "panel_global":
        steps_per_day = int(data.time_keys[:, 1].max()) + 1
    else:
        steps_per_day = int(np.unique(data.time_keys[:, 0], return_counts=True)[1].max())
    specification = STAEformerBackboneConfig(
        num_stations=data.values.shape[1],
        history_steps=int(model_config["history_steps"]),
        horizon_steps=int(model_config["horizon_steps"]),
        input_dim=data.values.shape[-1],
        steps_per_day=steps_per_day,
        num_layers=int(backbone_config.get("layers", 3)),
        num_heads=int(backbone_config.get("heads", 4)),
        feed_forward_dim=int(backbone_config.get("feed_forward_dim", 256)),
        adaptive_embedding_dim=int(backbone_config.get("adaptive_embedding_dim", 80)),
        dropout=float(backbone_config.get("dropout", 0.1)),
        time_encoding=time_encoding,
    )
    model = STAEformerBackbone(specification).to(device)
    model.set_time_keys(data.time_keys)

    training_stop = training_observation_stop(
        split_slices[0],
        history_steps=specification.history_steps,
        horizon_steps=specification.horizon_steps,
        observation_count=len(data.values),
    )
    train_values = torch.from_numpy(data.values[:training_stop]).float()
    mean = train_values.reshape(-1, 2).mean(dim=0)
    std = train_values.reshape(-1, 2).std(dim=0)
    model.set_standardization(mean, std)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(backbone_config["learning_rate"]),
        weight_decay=float(backbone_config["weight_decay"]),
    )
    max_epochs = int(
        args.epochs
        if args.epochs is not None
        else backbone_config["epochs"]
    )
    patience = int(backbone_config.get("patience", 0))
    gradient_clip = float(backbone_config.get("gradient_clip", 5.0))

    best_state = copy.deepcopy(model.state_dict())
    best_metrics = _evaluate(model, validation_loader, device)
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    train_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            history_values = batch[0].to(device)
            target = batch[1].to(device)
            origins = batch[-1].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model.forward_standardized(history_values, origins)
            scaled_target = (target - model.mean) / model.std
            loss = F.smooth_l1_loss(prediction, scaled_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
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
        print(
            f"epoch {epoch}: loss {history[-1]['loss']:.4f} "
            f"val {validation['station_score']:.4f}",
            flush=True,
        )
        if validation["station_score"] < best_metrics["station_score"]:
            best_metrics = validation
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if patience > 0 and stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - train_start
    inference_start = time.perf_counter()
    test_metrics = _evaluate(model, test_loader, device)
    inference_seconds = time.perf_counter() - inference_start
    result: dict[str, object] = {
        "seed": seed,
        "epochs_ran": len(history),
        "adapter": {
            "name": "staeformer",
            "time_encoding": time_encoding,
            "steps_per_day": steps_per_day,
        },
        "training_config": {
            "max_epochs": max_epochs,
            "patience": patience,
            "learning_rate": float(backbone_config["learning_rate"]),
            "weight_decay": float(backbone_config["weight_decay"]),
            "gradient_clip": gradient_clip,
            "batch_size": int(data_config["batch_size"]),
        },
        "data_split": {
            "train_ratio": float(data_config["train_ratio"]),
            "validation_ratio": float(data_config["validation_ratio"]),
            "history_steps": specification.history_steps,
            "horizon_steps": specification.horizon_steps,
        },
        "timing": {
            "train_seconds": train_seconds,
            "inference_seconds": inference_seconds,
        },
        "validation_metrics": best_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    checkpoint_path = (
        resolve_path(repository_root, args.checkpoint)
        if args.checkpoint is not None
        else resolve_path(repository_root, backbone_config["checkpoint"])
    )
    save_staeformer(checkpoint_path, model, metadata=result)
    metrics_path = (
        resolve_path(repository_root, args.metrics)
        if args.metrics is not None
        else checkpoint_path.with_suffix(".metrics.json")
    )
    save_json(metrics_path, result)
    print(f"saved STAEformer backbone checkpoint to {checkpoint_path}")
    return result


if __name__ == "__main__":
    main()
