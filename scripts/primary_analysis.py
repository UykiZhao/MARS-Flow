"""Primary paired statistics from dumped test predictions.

Reads the per-window test dumps written by ``dump_test_predictions.py``
(corrected prediction, raw backbone prediction, target per window) and
computes the manuscript's primary evidence layer for one system:

* raw / non-negative-clipped backbone and MARS-Flow station scores
  (mean +/- sample SD over seeds);
* paired reductions on the clipped basis (the paper's scoring policy) and
  the raw basis, plus the clipping-only component;
* two-stage hierarchical moving-block bootstrap intervals (95 % primary,
  99.9 % robustness view) under the pre-specified block rule
  ``ceil(n_win ** (1/3))`` with 10,000 replicates and RNG seed 20260916,
  exactly as ``paired_analysis.py``;
* a synchronized block-index variant (one sampled block-index set shared by
  every run in a replicate);
* per-seed Diebold-Mariano statistics with Newey-West HAC variance (lag 3)
  on window-level losses, and the sign of the point-level Wilcoxon
  signed-rank statistic;
* paired-seed Student-t intervals over the per-seed reductions;
* a block-length sensitivity view of the primary interval.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import stats

from mars_flow.utils import resolve_path, save_json
from scripts.paired_analysis import _hierarchical_bootstrap

RNG_SEED = 20260916


def _window_losses(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as dump:
        prediction = np.asarray(dump["prediction"], dtype=np.float64)
        backbone = np.asarray(dump["backbone"], dtype=np.float64)
        target = np.asarray(dump["target"], dtype=np.float64)
    def per_window(arr: np.ndarray) -> np.ndarray:
        return np.abs(arr - target).mean(axis=(1, 2, 3))
    return {
        "mars": per_window(prediction),
        "backbone_raw": per_window(backbone),
        "backbone_clipped": per_window(np.clip(backbone, 0.0, None)),
        "abs_err_mars": np.abs(prediction - target),
        "abs_err_backbone_clipped": np.abs(np.clip(backbone, 0.0, None) - target),
    }


def _summarize(diff_by_seed: list[np.ndarray], replicates: int,
               rng: np.random.Generator, block: int | None = None
               ) -> dict[str, object]:
    per_seed = [float(d.mean()) for d in diff_by_seed]
    if block is None:
        estimates = _hierarchical_bootstrap(
            diff_by_seed, replicates=replicates, rng=rng
        )
        block_used = max(
            1, int(np.ceil(min(len(d) for d in diff_by_seed) ** (1.0 / 3.0)))
        )
    else:
        estimates = _blocked_bootstrap(
            diff_by_seed, replicates=replicates, rng=rng, block=block,
            synchronized=False,
        )
        block_used = block
    return {
        "per_seed": per_seed,
        "mean": float(np.mean(per_seed)),
        "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
        "ci95": [float(np.percentile(estimates, 2.5)),
                 float(np.percentile(estimates, 97.5))],
        "ci999": [float(np.percentile(estimates, 0.05)),
                  float(np.percentile(estimates, 99.95))],
        "block_length": block_used,
    }


def _blocked_bootstrap(diff_by_seed, *, replicates, rng, block,
                       synchronized: bool) -> np.ndarray:
    """Moving-block bootstrap; optionally one shared index set per replicate."""
    counts = [len(d) for d in diff_by_seed]
    estimates = np.empty(replicates)
    n_seeds = len(diff_by_seed)
    for rep in range(replicates):
        chosen = rng.integers(0, n_seeds, size=n_seeds)
        shared_starts: dict[int, np.ndarray] = {}
        total = 0.0
        weight = 0
        for seed_index in chosen:
            series = diff_by_seed[seed_index]
            n = len(series)
            extended = np.concatenate([series, series[: block - 1]])
            if synchronized:
                if n not in shared_starts:
                    shared_starts[n] = rng.integers(
                        0, n, size=int(np.ceil(n / block))
                    )
                starts = shared_starts[n]
            else:
                starts = rng.integers(0, n, size=int(np.ceil(n / block)))
            sample = np.concatenate([extended[s: s + block] for s in starts])[:n]
            total += float(sample.mean()) * n
            weight += n
        estimates[rep] = total / max(weight, 1)
    return estimates


def _dm_hac(diffs: np.ndarray, lag: int) -> float:
    """Diebold-Mariano statistic with Newey-West HAC long-run variance."""
    n = len(diffs)
    mean = float(diffs.mean())
    centered = diffs - mean
    gamma0 = float(centered @ centered / n)
    long_run = gamma0
    for k in range(1, lag + 1):
        cov = float(centered[k:] @ centered[:-k] / n)
        long_run += 2.0 * (1.0 - k / (lag + 1)) * cov
    return mean / np.sqrt(long_run / n)


def _t_interval(values: list[float], level: float) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    quantile = float(stats.t.ppf((1.0 + level) / 2.0, n - 1))
    half = quantile * sd / np.sqrt(n)
    return [mean - half, mean + half]


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=str, required=True)
    parser.add_argument("--dump-dir", type=Path, default=Path("outputs/preds"))
    parser.add_argument("--dump-prefix", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--hac-lag", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    dump_dir = resolve_path(repository_root, args.dump_dir)

    per_seed: dict[int, dict[str, np.ndarray]] = {}
    for seed in args.seeds:
        path = dump_dir / f"{args.dump_prefix}_seed{seed}.npz"
        per_seed[seed] = _window_losses(path)
        print(
            f"seed {seed}: raw={per_seed[seed]['backbone_raw'].mean():.4f} "
            f"clipped={per_seed[seed]['backbone_clipped'].mean():.4f} "
            f"mars={per_seed[seed]['mars'].mean():.4f}",
            flush=True,
        )

    def series(key: str) -> list[np.ndarray]:
        return [per_seed[s][key] for s in args.seeds]

    def score_stats(key: str) -> dict[str, float]:
        values = [float(per_seed[s][key].mean()) for s in args.seeds]
        return {
            "per_seed": values,
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }

    rng = np.random.default_rng(RNG_SEED)
    report: dict[str, object] = {
        "system": args.system,
        "seeds": args.seeds,
        "replicates": args.replicates,
        "rng_seed": RNG_SEED,
        "scores": {
            "backbone_raw": score_stats("backbone_raw"),
            "backbone_clipped": score_stats("backbone_clipped"),
            "mars": score_stats("mars"),
        },
    }

    seeds_list = list(args.seeds)
    diff_clipped = [
        per_seed[s]["backbone_clipped"] - per_seed[s]["mars"] for s in seeds_list
    ]
    diff_raw = [
        per_seed[s]["backbone_raw"] - per_seed[s]["mars"] for s in seeds_list
    ]
    diff_clip_only = [
        per_seed[s]["backbone_raw"] - per_seed[s]["backbone_clipped"]
        for s in seeds_list
    ]

    report["reduction_clipped_basis"] = _summarize(diff_clipped, args.replicates, rng)
    report["reduction_raw_basis"] = _summarize(diff_raw, args.replicates, rng)
    report["clip_only"] = _summarize(diff_clip_only, args.replicates, rng)

    # Synchronized block-index variant on the clipped basis.
    block = report["reduction_clipped_basis"]["block_length"]
    synchronized = _blocked_bootstrap(
        diff_clipped, replicates=args.replicates, rng=rng, block=block,
        synchronized=True,
    )
    report["synchronized_clipped"] = {
        "ci95": [float(np.percentile(synchronized, 2.5)),
                 float(np.percentile(synchronized, 97.5))],
        "ci999": [float(np.percentile(synchronized, 0.05)),
                  float(np.percentile(synchronized, 99.95))],
        "block_length": block,
    }

    # Block-length sensitivity of the primary interval.
    sensitivity: dict[str, object] = {}
    for candidate in sorted({max(1, block // 2), block, 2 * block}):
        estimates = _blocked_bootstrap(
            diff_clipped, replicates=args.replicates, rng=rng,
            block=candidate, synchronized=False,
        )
        sensitivity[str(candidate)] = [
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
        ]
    report["block_length_sensitivity"] = sensitivity

    # Per-seed Diebold-Mariano (Newey-West HAC) and Wilcoxon sign.
    # The DM statistic is computed on (MARS-Flow minus clipped-backbone)
    # window-loss differences, so a negative statistic favors MARS-Flow.
    dm_stats = []
    wilcoxon_rows = []
    for seed, diff in zip(seeds_list, diff_clipped):
        dm_stats.append(float(_dm_hac(-diff, args.hac_lag)))
        point_diff = (
            per_seed[seed]["abs_err_backbone_clipped"]
            - per_seed[seed]["abs_err_mars"]
        ).ravel()
        point_diff = point_diff[point_diff != 0.0]
        result = stats.wilcoxon(point_diff)
        wilcoxon_rows.append(
            {
                "seed": seed,
                "statistic": float(result.statistic),
                "z_sign": int(np.sign(point_diff.mean())),
                "n_nonzero": int(len(point_diff)),
            }
        )
    report["diebold_mariano"] = {
        "hac_lag": args.hac_lag,
        "per_seed": dm_stats,
        "min": float(min(dm_stats)),
        "max": float(max(dm_stats)),
    }
    report["wilcoxon"] = wilcoxon_rows

    # Paired-seed Student-t intervals on both bases.
    report["paired_t"] = {
        "clipped": {
            "ci95": _t_interval(report["reduction_clipped_basis"]["per_seed"], 0.95),
            "ci999": _t_interval(report["reduction_clipped_basis"]["per_seed"], 0.999),
        },
        "raw": {
            "ci95": _t_interval(report["reduction_raw_basis"]["per_seed"], 0.95),
            "ci999": _t_interval(report["reduction_raw_basis"]["per_seed"], 0.999),
        },
    }

    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved primary analysis to {args.output}")
    return report


if __name__ == "__main__":
    main()
