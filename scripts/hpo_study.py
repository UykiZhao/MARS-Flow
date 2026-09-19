"""Validation-selection grid study (the manuscript's HPO protocol).

Replays the pre-specified selection protocol on Shanghai with frozen AGCRN
backbones and records every run's validation station score:

  stage 1: nine seed-1 candidates = hidden widths {64, 96, 128} x learning
           rates {3e-4, 5e-4, 1e-3} at tau = 7.5;
  stage 2: the two best stage-1 candidates plus the initial configuration
           (width 64, lr 5e-4) confirmed with seeds 2 and 3;
  stage 3: tau in {5, 10} over seeds 1-3 at the selected width/rate,
           reusing the three tau = 7.5 runs.

21 validation runs in total. Selection: lowest three-seed validation mean;
a pre-specified 0.005 near-tie rule keeps the tighter bound. Each run is a
subprocess call of ``train.py`` with CLI overrides; per-run metrics land in
``outputs/hpo/`` and the summary in ``outputs/hpo_study.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mars_flow.utils import resolve_path, save_json

GRID_WIDTHS = [64, 96, 128]
GRID_LRS = [3e-4, 5e-4, 1e-3]
INITIAL = (64, 5e-4)
TAU_REVIEW = [5.0, 10.0]
NEAR_TIE = 0.005


def run_one(repo: Path, tag: str, seed: int, width: int, lr: float,
            tau: float, python: str) -> dict[str, object]:
    metrics_path = Path(f"outputs/hpo/metrics_{tag}_seed{seed}.json")
    checkpoint_path = Path(f"checkpoints/hpo/head_{tag}_seed{seed}.pt")
    if (repo / metrics_path).exists():
        with open(repo / metrics_path) as handle:
            metrics = json.load(handle)
        return {
            "tag": tag,
            "seed": seed,
            "hidden_dim": width,
            "learning_rate": lr,
            "residual_bound": tau,
            "validation_station_score": metrics["best_validation_metrics"]["station_score"],
            "test_station_score": metrics["test_metrics"]["station_score"],
            "wall_seconds": metrics.get("timing", {}).get("train_seconds", float("nan")),
        }
    command = [
        python, "train.py",
        "--config", "configs/agcrn_shanghai.yaml",
        "--seed", str(seed),
        "--variant", "base",
        "--hidden-dim", str(width),
        "--learning-rate", str(lr),
        "--residual-bound", str(tau),
        "--backbone-checkpoint", f"checkpoints/agcrn_shanghai_seed{seed}.pt",
        "--checkpoint", str(checkpoint_path),
        "--metrics", str(metrics_path),
    ]
    started = time.perf_counter()
    subprocess.run(
        command, cwd=repo, check=True,
        stdout=open(repo / f"outputs/hpo/log_{tag}_seed{seed}.txt", "w"),
        stderr=subprocess.STDOUT,
    )
    elapsed = time.perf_counter() - started
    with open(repo / metrics_path) as handle:
        metrics = json.load(handle)
    return {
        "tag": tag,
        "seed": seed,
        "hidden_dim": width,
        "learning_rate": lr,
        "residual_bound": tau,
        "validation_station_score": metrics["best_validation_metrics"]["station_score"],
        "test_station_score": metrics["test_metrics"]["station_score"],
        "wall_seconds": metrics.get("timing", {}).get("train_seconds", elapsed),
    }


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=str, default="python")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    (repo / "outputs/hpo").mkdir(parents=True, exist_ok=True)
    (repo / "checkpoints/hpo").mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, object]] = []

    # Stage 1: nine seed-1 width x rate candidates at tau = 7.5.
    stage1: dict[tuple[int, float], dict[str, object]] = {}
    for width in GRID_WIDTHS:
        for lr in GRID_LRS:
            tag = f"w{width}_lr{lr:g}"
            record = run_one(repo, tag, 1, width, lr, 7.5, args.python)
            runs.append(record)
            stage1[(width, lr)] = record
            print(f"stage1 {tag}: val {record['validation_station_score']:.4f}",
                  flush=True)

    # Stage 2: confirm the two best candidates and the initial configuration
    # with seeds 2 and 3.
    ranked = sorted(
        stage1, key=lambda key: stage1[key]["validation_station_score"]
    )
    stage2_configs = list(dict.fromkeys([ranked[0], ranked[1], INITIAL]))
    for width, lr in stage2_configs:
        for seed in (2, 3):
            tag = f"w{width}_lr{lr:g}"
            record = run_one(repo, tag, seed, width, lr, 7.5, args.python)
            runs.append(record)
            print(f"stage2 {tag} seed{seed}: val "
                  f"{record['validation_station_score']:.4f}", flush=True)

    def mean_val(width: int, lr: float, tau: float) -> float:
        values = [
            r["validation_station_score"]
            for r in runs
            if r["hidden_dim"] == width and r["learning_rate"] == lr
            and r["residual_bound"] == tau
        ]
        return sum(values) / len(values)

    selected = min(stage2_configs, key=lambda key: mean_val(key[0], key[1], 7.5))
    sel_width, sel_lr = selected
    print(f"selected width/rate: {sel_width} / {sel_lr:g}", flush=True)

    # Stage 3: bound review at the selected width/rate over three seeds,
    # reusing the tau = 7.5 runs.
    for tau in TAU_REVIEW:
        for seed in (1, 2, 3):
            tag = f"w{sel_width}_lr{sel_lr:g}_tau{tau:g}"
            record = run_one(repo, tag, seed, sel_width, sel_lr, tau, args.python)
            runs.append(record)
            print(f"stage3 tau={tau:g} seed{seed}: val "
                  f"{record['validation_station_score']:.4f}", flush=True)

    bound_means = {
        tau: mean_val(sel_width, sel_lr, tau) for tau in [7.5, *TAU_REVIEW]
    }
    best_tau = min(bound_means, key=bound_means.get)
    selected_tau = best_tau
    for tau, value in sorted(bound_means.items()):
        # Pre-specified near-tie rule: keep the tighter bound within 0.005.
        if tau < best_tau and value - bound_means[best_tau] <= NEAR_TIE:
            selected_tau = tau

    summary: dict[str, object] = {
        "protocol": {
            "stage1_widths": GRID_WIDTHS,
            "stage1_lrs": GRID_LRS,
            "initial": list(INITIAL),
            "tau_review": TAU_REVIEW,
            "near_tie": NEAR_TIE,
            "run_count": len(runs),
        },
        "runs": runs,
        "stage2_configs": [list(c) for c in stage2_configs],
        "selected": {
            "hidden_dim": sel_width,
            "learning_rate": sel_lr,
            "residual_bound": selected_tau,
        },
        "validation_means": {
            f"w{width}_lr{lr:g}": mean_val(width, lr, 7.5)
            for width, lr in stage2_configs
        },
        "bound_means": {f"tau{tau:g}": v for tau, v in bound_means.items()},
    }
    save_json(repo / "outputs/hpo_study.json", summary)
    print(f"saved HPO study to outputs/hpo_study.json ({len(runs)} runs)")
    return summary


if __name__ == "__main__":
    main()
