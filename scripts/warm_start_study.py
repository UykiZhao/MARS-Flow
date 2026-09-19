"""Warm-start control arm: continued training of the deployed backbone.

The closest in-place alternative to a frozen-backbone correction is
continued training (fine-tuning) of the deployed weights. This script gives
that alternative the same wall-clock budget the residual head used
(per seed, read from the head run's recorded ``timing.train_seconds``),
at a reduced learning rate (one tenth of the backbone training rate by
default), with the backbone's own training recipe (smooth-L1, gradient
clipping at 5, validation selection of the best state). No correction head
is involved; the updated backbone is evaluated on the identical test windows
under the same non-negative clipping policy as every other row.

Outputs per-seed test scores, per-window loss series (for paired
intervals), and the budget actually consumed to
``outputs/warmstart_study.json`` + ``outputs/preds/warmstart_shanghai_seed*.npz``.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from mars_flow.agcrn_backbone import load_agcrn
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.metrics import flow_metrics
from mars_flow.utils import (
    load_config,
    resolve_path,
    save_json,
    select_device,
    set_seed,
)


def _evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for history, target in loader:
            prediction = model(history.to(device))["prediction"]
            predictions.append(prediction.cpu().numpy())
            targets.append(target.numpy())
    return flow_metrics(np.concatenate(predictions), np.concatenate(targets))


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/agcrn_shanghai.yaml"))
    parser.add_argument("--system", type=str, default="shanghai")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--budget-pattern",
        type=str,
        default="outputs/hpo/metrics_w128_lr0.001_seed{seed}.json",
        help="head-run metrics JSON whose timing.train_seconds sets the budget",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/warmstart_study.json"))
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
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

    report: dict[str, object] = {
        "system": args.system,
        "learning_rate": args.learning_rate,
        "seeds": args.seeds,
        "runs": [],
    }
    for seed in args.seeds:
        set_seed(seed)
        backbone_path = resolve_path(
            repository_root, f"checkpoints/agcrn_{args.system}_seed{seed}.pt"
        )
        model, metadata = load_agcrn(backbone_path, device=device)
        budget_path = resolve_path(
            repository_root, Path(args.budget_pattern.format(seed=seed))
        )
        with open(budget_path) as handle:
            budget = float(json.load(handle)["timing"]["train_seconds"])

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=float(backbone_config.get("weight_decay", 1e-4)),
        )
        gradient_clip = float(backbone_config.get("gradient_clip", 5.0))
        best_state = copy.deepcopy(model.state_dict())
        best_metrics = _evaluate(model, validation_loader, device)
        epochs_done = 0
        started = time.perf_counter()
        while time.perf_counter() - started < budget:
            model.train()
            for history, target in train_loader:
                if time.perf_counter() - started >= budget:
                    break
                history = history.to(device)
                target = target.to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model.forward_standardized(history)
                scaled_target = (target - model.mean) / model.std
                loss = F.smooth_l1_loss(prediction, scaled_target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            epochs_done += 1
            validation = _evaluate(model, validation_loader, device)
            if validation["station_score"] < best_metrics["station_score"]:
                best_metrics = validation
                best_state = copy.deepcopy(model.state_dict())
        elapsed = time.perf_counter() - started

        model.load_state_dict(best_state)
        test_metrics = _evaluate(model, test_loader, device)
        # Per-window clipped loss series for paired intervals.
        model.eval()
        losses, targets_all = [], []
        with torch.no_grad():
            for history, target in test_loader:
                prediction = model(history.to(device))["prediction"]
                clipped = prediction.clamp_min(0.0).cpu().numpy()
                losses.append(
                    np.abs(clipped - target.numpy()).mean(axis=(1, 2, 3))
                )
                targets_all.append(target.numpy())
        np.savez(
            resolve_path(
                repository_root,
                f"outputs/preds/warmstart_{args.system}_seed{seed}.npz",
            ),
            window_loss=np.concatenate(losses).astype(np.float32),
            target=np.concatenate(targets_all).astype(np.float32),
        )
        record = {
            "seed": seed,
            "budget_seconds": budget,
            "elapsed_seconds": elapsed,
            "epochs_done": epochs_done,
            "validation_station_score": best_metrics["station_score"],
            "test_station_score": test_metrics["station_score"],
        }
        report["runs"].append(record)
        print(
            f"seed {seed}: budget {budget:.1f}s, {epochs_done} epochs, "
            f"val {best_metrics['station_score']:.4f}, "
            f"test {test_metrics['station_score']:.4f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    scores = [r["test_station_score"] for r in report["runs"]]
    report["test_station_score_mean"] = float(np.mean(scores))
    report["test_station_score_sd"] = float(np.std(scores, ddof=1))
    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved warm-start study to {args.output}")
    return report


if __name__ == "__main__":
    main()
