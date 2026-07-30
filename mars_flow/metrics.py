from __future__ import annotations

import math

import numpy as np


def flow_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
        )
    error = prediction - target
    absolute = np.abs(error)
    metrics = {
        "mae": float(absolute.mean()),
        "rmse": float(math.sqrt(np.square(error).mean())),
        "relative_l1": float(absolute.sum() / max(np.abs(target).sum(), 1e-8)),
    }
    if prediction.shape[-1] >= 2:
        entry_error = absolute[..., 0]
        exit_error = absolute[..., 1]
        metrics["entry_mae"] = float(entry_error.mean())
        metrics["exit_mae"] = float(exit_error.mean())
        metrics["station_score"] = 0.5 * (
            metrics["entry_mae"] + metrics["exit_mae"]
        )
    return metrics
