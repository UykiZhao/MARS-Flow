"""GRU-tier paired analysis: base probe head vs. the per-station-bound variant.

Regenerates ``outputs/final_ci.json`` from the released checkpoints so the
variant table's GRU-probe row interval is reproducible: per-window test loss
series for the base and per-station-bound probe heads, paired per seed, with
the paper's hierarchical moving-block bootstrap (10,000 replicates, RNG seed
20260916, block rule ceil(n_win ** (1/3))). Shanghai uses seeds 1-5 with the
four matched station-bound seeds 2-5; Hangzhou uses seeds 1-3 with the two
matched station-bound seeds 2-3.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mars_flow.utils import resolve_path, save_json
from scripts.paired_analysis import _hierarchical_bootstrap, _window_errors

RNG_SEED = 20260916


def main() -> dict[str, object]:
    repository_root = Path(__file__).resolve().parents[1]
    import torch

    from mars_flow.data import load_prepared_data
    from mars_flow.utils import load_config, select_device

    rng = np.random.default_rng(RNG_SEED)
    report: dict[str, object] = {}

    for tag, system, pairs in [
        ("gru_sh_sb", "shanghai",
         [("checkpoints/mars_flow.pt", None)]
         + [(f"checkpoints/mars_flow_gru_shanghai_seed{s}.pt",
             f"checkpoints/mars_flow_station_bound_grush_seed{s}.pt")
            for s in (2, 3, 4, 5)]),
        ("gru_hz_sb", "hangzhou",
         [("checkpoints/hangzhou_mars_flow.pt", None)]
         + [(f"checkpoints/mars_flow_gru_hangzhou_seed{s}.pt",
             f"checkpoints/mars_flow_station_bound_gruhz_seed{s}.pt")
            for s in (2, 3)]),
    ]:
        config = load_config(
            repository_root / f"configs/agcrn_{system}.yaml"
        )
        device = select_device("auto")
        data = load_prepared_data(
            repository_root / "data"
            / ("metroflow.npz" if system == "shanghai" else "hz_metroflow.npz")
        )
        diffs, gains = [], []
        for base_path, sb_path in pairs:
            base_series = _window_errors(
                resolve_path(repository_root, Path(base_path)), data, config,
                device, context_keep="keep_all_sentinel",
            )
            if sb_path is None:
                continue
            sb_series = _window_errors(
                resolve_path(repository_root, Path(sb_path)), data, config,
                device, context_keep="keep_all_sentinel",
            )
            gains.append(
                float(base_series[:, 1].mean() - sb_series[:, 0].mean())
            )
            diffs.append(base_series[:, 0] - sb_series[:, 0])
            print(
                f"{tag}: base {base_series[:, 0].mean():.4f} "
                f"(backbone {base_series[:, 1].mean():.4f}) -> "
                f"sb {sb_series[:, 0].mean():.4f}",
                flush=True,
            )
        estimates = _hierarchical_bootstrap(diffs, replicates=10000, rng=rng)
        tier_diffs = [
            _window_errors(
                resolve_path(repository_root, Path(base_path)), data, config,
                device, context_keep="keep_all_sentinel",
            )[:, 1]
            - _window_errors(
                resolve_path(repository_root, Path(sb_path)), data, config,
                device, context_keep="keep_all_sentinel",
            )[:, 0]
            for base_path, sb_path in pairs if sb_path is not None
        ]
        tier_estimates = _hierarchical_bootstrap(
            tier_diffs, replicates=10000, rng=rng
        )
        per_seed = [float(d.mean()) for d in diffs]
        report[tag] = {
            "per_seed_gain": gains,
            "mean": float(np.mean(gains)),
            "sd": float(np.std(gains, ddof=1)),
            "ci95": [float(np.percentile(tier_estimates, 2.5)),
                     float(np.percentile(tier_estimates, 97.5))],
            "variant_vs_base": {
                "per_seed": per_seed,
                "mean": float(np.mean(per_seed)),
                "sd": float(np.std(per_seed, ddof=1)),
                "ci95": [float(np.percentile(estimates, 2.5)),
                         float(np.percentile(estimates, 97.5))],
            },
        }

    save_json(repository_root / "outputs/final_ci.json", report)
    print("regenerated outputs/final_ci.json")
    return report


if __name__ == "__main__":
    main()
