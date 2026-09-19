from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mars_flow.data import chronological_splits, load_prepared_data
from mars_flow.utils import load_config, resolve_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Operational threshold-crossing and tail analysis over dumped "
            "per-window test predictions, plus case-study series extraction."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/mars_flow.yaml"))
    parser.add_argument("--preds-dir", type=Path, default=Path("outputs/preds"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/operational_analysis.json")
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    data_config = config["data"]
    history_steps = 12
    horizon_steps = 3

    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    values = data.values
    window_count = len(values) - history_steps - horizon_steps + 1
    split_slices = chronological_splits(
        window_count,
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        horizon_steps=horizon_steps,
    )
    train_slice, _, test_slice = split_slices
    print(
        f"splits: train 0..{train_slice.stop} val / test {test_slice.start}..{test_slice.stop}"
    )

    train_targets = np.stack(
        [
            values[i + history_steps : i + history_steps + horizon_steps]
            for i in range(train_slice.start or 0, train_slice.stop or 0)
        ]
    )
    pool = train_targets.reshape(-1)
    q90 = float(np.quantile(pool, 0.90))
    q99 = float(np.quantile(pool, 0.99))
    print(f"training-target quantiles: q90={q90:.4f} q99={q99:.4f}")

    thresholds = [10.0, 20.0, 30.0, 50.0]
    per_seed: list[dict[str, object]] = []
    dumps: dict[int, dict[str, np.ndarray]] = {}
    for seed in args.seeds:
        with np.load(
            resolve_path(repository_root, args.preds_dir)
            / f"agcrn_shanghai_seed{seed}.npz"
        ) as payload:
            dump = {name: np.asarray(payload[name]) for name in payload.files}
        dumps[seed] = dump
        target = dump["target"]
        backbone = np.maximum(dump["backbone"], 0.0)
        corrected = dump["prediction"]
        err_bb = np.abs(backbone - target)
        err_mf = np.abs(corrected - target)

        entry_mae_bb = float(err_bb[..., 0].mean())
        exit_mae_bb = float(err_bb[..., 1].mean())
        entry_mae_mf = float(err_mf[..., 0].mean())
        exit_mae_mf = float(err_mf[..., 1].mean())

        record: dict[str, object] = {
            "seed": seed,
            "station_score_backbone_clipped": (entry_mae_bb + exit_mae_bb) / 2.0,
            "station_score_mars": (entry_mae_mf + exit_mae_mf) / 2.0,
            "max_abs_error_backbone": float(err_bb.max()),
            "max_abs_error_mars": float(err_mf.max()),
            "p999_abs_error_backbone": float(np.quantile(err_bb, 0.999)),
            "p999_abs_error_mars": float(np.quantile(err_mf, 0.999)),
            "station_p90_backbone": float(
                np.quantile(err_bb.mean(axis=(0, 1, 3)), 0.9)
            ),
            "station_p90_mars": float(
                np.quantile(err_mf.mean(axis=(0, 1, 3)), 0.9)
            ),
            "station_max_backbone": float(err_bb.mean(axis=(0, 1, 3)).max()),
            "station_max_mars": float(err_mf.mean(axis=(0, 1, 3)).max()),
            "strata": {},
            "thresholds": {},
        }
        for label, quantile in (("q90", q90), ("q99", q99)):
            mask = target >= quantile
            reduction = float((err_bb - err_mf)[mask].mean())
            record["strata"][label] = {
                "count": int(mask.sum()),
                "mae_backbone": float(err_bb[mask].mean()),
                "mae_mars": float(err_mf[mask].mean()),
                "mae_reduction": reduction,
            }
            for bound in thresholds:
                busy_bb = err_bb[mask]
                busy_mf = err_mf[mask]
                share_bb = float((busy_bb >= bound).mean())
                share_mf = float((busy_mf >= bound).mean())
                mass_bb = float(np.maximum(busy_bb - bound, 0.0).sum())
                mass_mf = float(np.maximum(busy_mf - bound, 0.0).sum())
                record["thresholds"][f"{label}_ge_{int(bound)}"] = {
                    "share_backbone": share_bb,
                    "share_mars": share_mf,
                    "share_relative_reduction": (
                        (share_bb - share_mf) / share_bb if share_bb > 0 else 0.0
                    ),
                    "excess_mass_backbone": mass_bb,
                    "excess_mass_mars": mass_mf,
                    "excess_mass_relative_reduction": (
                        (mass_bb - mass_mf) / mass_bb if mass_bb > 0 else 0.0
                    ),
                }
        per_seed.append(record)
        print(
            f"seed {seed}: bb_clipped={record['station_score_backbone_clipped']:.4f} "
            f"mars={record['station_score_mars']:.4f} "
            f"q90_red={record['strata']['q90']['mae_reduction']:.4f} "
            f"q99_red={record['strata']['q99']['mae_reduction']:.4f}"
        )

    def aggregate(key_path: list[str]) -> dict[str, float]:
        values_list = []
        for record in per_seed:
            node = record
            for key in key_path:
                node = node[key]
            values_list.append(float(node))
        array = np.asarray(values_list)
        return {"mean": float(array.mean()), "sd": float(array.std(ddof=1))}

    summary: dict[str, object] = {
        "q90_threshold": q90,
        "q99_threshold": q99,
        "station_score_backbone_clipped": aggregate(["station_score_backbone_clipped"]),
        "station_score_mars": aggregate(["station_score_mars"]),
        "max_abs_error_backbone": aggregate(["max_abs_error_backbone"]),
        "max_abs_error_mars": aggregate(["max_abs_error_mars"]),
        "p999_abs_error_backbone": aggregate(["p999_abs_error_backbone"]),
        "p999_abs_error_mars": aggregate(["p999_abs_error_mars"]),
        "station_p90_backbone": aggregate(["station_p90_backbone"]),
        "station_p90_mars": aggregate(["station_p90_mars"]),
        "station_max_backbone": aggregate(["station_max_backbone"]),
        "station_max_mars": aggregate(["station_max_mars"]),
        "strata": {},
        "thresholds": {},
        "per_seed": per_seed,
    }
    for label in ("q90", "q99"):
        summary["strata"][label] = {
            "mae_backbone": aggregate(["strata", label, "mae_backbone"]),
            "mae_mars": aggregate(["strata", label, "mae_mars"]),
            "mae_reduction": aggregate(["strata", label, "mae_reduction"]),
            "count": per_seed[0]["strata"][label]["count"],
        }
        for bound in thresholds:
            key = f"{label}_ge_{int(bound)}"
            summary["thresholds"][key] = {
                "share_backbone": aggregate(["thresholds", key, "share_backbone"]),
                "share_mars": aggregate(["thresholds", key, "share_mars"]),
                "share_relative_reduction": aggregate(
                    ["thresholds", key, "share_relative_reduction"]
                ),
                "excess_mass_relative_reduction": aggregate(
                    ["thresholds", key, "excess_mass_relative_reduction"]
                ),
            }

    # Case-study extraction (seed 1): horizon-1 entry series over the test split.
    seed_one = dumps[args.seeds[0]]
    origins = seed_one["origins"]
    order = np.argsort(origins)
    origins = origins[order]
    prediction = seed_one["prediction"][order]
    backbone = np.maximum(seed_one["backbone"], 0.0)[order]
    target = seed_one["target"][order]
    demand = values[: (train_slice.stop or 0) + history_steps].sum(axis=(0, 2))
    ranked = np.argsort(-demand)
    per_station_gain = (
        np.abs(backbone - target) - np.abs(prediction - target)
    ).mean(axis=(0, 1, 3))
    case_stations = [int(ranked[0])]
    for station in ranked[1:50]:
        if per_station_gain[station] > 0:
            case_stations.append(int(station))
        if len(case_stations) >= 3:
            break

    horizon_one = 0
    target_times = origins + history_steps + horizon_one
    case_study: dict[str, object] = {}
    for station in case_stations:
        series_true = target[:, horizon_one, station, 0]
        series_bb = backbone[:, horizon_one, station, 0]
        series_mf = prediction[:, horizon_one, station, 0]
        # busiest contiguous 3-day span (102 slots/day -> 306 target times)
        day = 102
        span = 3 * day
        totals = np.convolve(series_true, np.ones(span), mode="valid")
        best = int(np.argmax(totals))
        slot_in_day = (target_times % day).astype(int)
        case_study[str(station)] = {
            "station_index": station,
            "demand_rank": int(np.where(ranked == station)[0][0]),
            "per_station_gain": float(per_station_gain[station]),
            "window": [best, best + span],
            "slot_in_day": slot_in_day[best : best + span].tolist(),
            "target": series_true[best : best + span].tolist(),
            "backbone": series_bb[best : best + span].tolist(),
            "mars": series_mf[best : best + span].tolist(),
            "mae_backbone_span": float(
                np.abs(series_bb[best : best + span] - series_true[best : best + span]).mean()
            ),
            "mae_mars_span": float(
                np.abs(series_mf[best : best + span] - series_true[best : best + span]).mean()
            ),
        }
        print(
            f"case station {station}: rank {case_study[str(station)]['demand_rank']} "
            f"gain {per_station_gain[station]:.4f} span mae "
            f"{case_study[str(station)]['mae_backbone_span']:.2f} -> "
            f"{case_study[str(station)]['mae_mars_span']:.2f}"
        )
    summary["case_study"] = case_study

    output_path = resolve_path(repository_root, args.output)
    with open(output_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"saved {output_path}")
    return summary


if __name__ == "__main__":
    main()
