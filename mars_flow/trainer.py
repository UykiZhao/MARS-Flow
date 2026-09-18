from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .metrics import flow_metrics
from .model import MARSFlow


@dataclass(frozen=True)
class TrainingConfig:
    residual_pretrain_epochs: int = 3
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    patience: int = 10


def _batch(
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    history = batch[0].to(device)
    target = batch[1].to(device)
    context = None
    if len(batch) >= 3 and batch[2].numel() > 0:
        context = batch[2].to(device)
    origins = batch[3].to(device) if len(batch) >= 4 else None
    return history, target, context, origins


def evaluate(
    model: MARSFlow,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    predictions: list[np.ndarray] = []
    backbones: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    corrections: list[np.ndarray] = []
    with torch.no_grad():
        for raw_batch in loader:
            history, target, context, origins = _batch(raw_batch, device)
            output = model(history, context, origins=origins)
            predictions.append(output["prediction"].cpu().numpy())
            backbones.append(output["backbone_prediction"].cpu().numpy())
            targets.append(target.cpu().numpy())
            corrections.append(output["correction"].cpu().numpy())
    if not predictions:
        raise ValueError("cannot evaluate an empty loader")
    prediction = np.concatenate(predictions)
    backbone = np.concatenate(backbones)
    target = np.concatenate(targets)
    correction = np.concatenate(corrections)
    metrics = flow_metrics(prediction, target)
    backbone_metrics = flow_metrics(backbone, target)
    metrics.update(
        {f"backbone_{name}": value for name, value in backbone_metrics.items()}
    )
    metrics["correction_abs_mean"] = float(np.abs(correction).mean())
    metrics["correction_abs_max"] = float(np.abs(correction).max())
    return metrics


def _train_epoch(
    model: MARSFlow,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    residual_pretraining: bool,
    gradient_clip: float,
) -> float:
    model.train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    losses: list[float] = []
    for raw_batch in loader:
        history, target, context, origins = _batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(history, context, origins=origins)
        if residual_pretraining:
            bound = model.current_bound().detach()
            residual_target = (
                target - output["backbone_prediction"]
            ).detach().clamp(min=-bound, max=bound)
            loss = F.smooth_l1_loss(
                output["bounded_residual"],
                residual_target,
            )
        else:
            loss = F.smooth_l1_loss(output["prediction"], target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, gradient_clip)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def fit(
    model: MARSFlow,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, Any]:
    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: list[dict[str, float | int | str]] = []

    for epoch in range(1, config.residual_pretrain_epochs + 1):
        loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            residual_pretraining=True,
            gradient_clip=config.gradient_clip,
        )
        validation = evaluate(model, validation_loader, device)
        history.append(
            {
                "stage": "residual_pretraining",
                "epoch": epoch,
                "loss": loss,
                "validation_station_score": validation["station_score"],
            }
        )

    best_state = copy.deepcopy(model.state_dict())
    best_metrics = evaluate(model, validation_loader, device)
    best_score = best_metrics["station_score"]
    stale_epochs = 0

    for epoch in range(1, config.epochs + 1):
        loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            residual_pretraining=False,
            gradient_clip=config.gradient_clip,
        )
        validation = evaluate(model, validation_loader, device)
        score = validation["station_score"]
        history.append(
            {
                "stage": "training",
                "epoch": epoch,
                "loss": loss,
                "validation_station_score": score,
            }
        )
        if score < best_score:
            best_score = score
            best_metrics = validation
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if config.patience > 0 and stale_epochs >= config.patience:
            break

    model.load_state_dict(best_state)
    return {
        "training_config": asdict(config),
        "history": history,
        "best_validation_metrics": best_metrics,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }
