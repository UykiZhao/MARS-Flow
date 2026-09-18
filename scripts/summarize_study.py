#!/usr/bin/env python3
"""Collect backbone/MARS-Flow metrics JSONs into a per-seed comparison table.

Usage: summarize_study.py [glob ...]   (default: outputs/metrics_agcrn_*.json)
"""
from __future__ import annotations

import glob
import json
import sys


def row(path: str) -> dict[str, object]:
    summary = json.load(open(path))
    tm = summary["test_metrics"]
    backbone_meta = summary.get("backbone_metadata", {})
    return {
        "file": path.split("/")[-1],
        "seed": backbone_meta.get("seed", summary.get("training_config", {}).get("seed", "?")),
        "backbone_test": tm["backbone_station_score"],
        "mars_test": tm["station_score"],
        "abs_gain": tm["backbone_station_score"] - tm["station_score"],
        "rel_gain_pct": 100.0
        * (tm["backbone_station_score"] - tm["station_score"])
        / tm["backbone_station_score"],
        "corr_abs_mean": tm["correction_abs_mean"],
        "corr_abs_max": tm["correction_abs_max"],
        "val_score": summary["best_validation_metrics"]["station_score"],
    }


def main() -> None:
    paths = sys.argv[1:] or sorted(glob.glob("outputs/metrics_*.json"))
    rows = [row(p) for p in paths]
    if not rows:
        print("no metrics files found")
        return
    header = (
        f"{'file':<46} {'seed':>4} {'backbone':>9} {'mars':>9} "
        f"{'abs_gain':>9} {'rel%':>6} {'|Δ|mean':>8} {'|Δ|max':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda r: (str(r["file"]), r["seed"])):
        print(
            f"{r['file']:<46} {str(r['seed']):>4} {r['backbone_test']:>9.4f} "
            f"{r['mars_test']:>9.4f} {r['abs_gain']:>9.4f} {r['rel_gain_pct']:>6.2f} "
            f"{r['corr_abs_mean']:>8.4f} {r['corr_abs_max']:>7.2f}"
        )
    gains = [r["abs_gain"] for r in rows]
    rels = [r["rel_gain_pct"] for r in rows]
    n = len(rows)
    print("-" * len(header))
    print(
        f"mean ± sd: abs_gain {sum(gains)/n:.4f} ± "
        f"{(sum((g - sum(gains)/n) ** 2 for g in gains) / max(n - 1, 1)) ** 0.5:.4f}, "
        f"rel {sum(rels)/n:.2f}% ± "
        f"{(sum((g - sum(rels)/n) ** 2 for g in rels) / max(n - 1, 1)) ** 0.5:.2f}"
    )


if __name__ == "__main__":
    main()
