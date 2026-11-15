"""No-training Round-1 recomputation from released prediction dumps.

Only ``outputs/preds/*.npz``, prepared data, checkpoints, and primary-analysis
JSON files are read. Every generated file is confined to ``outputs/round1``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from mars_flow.data import load_prepared_data
from mars_flow.metrics import flow_metrics
from mars_flow.utils import save_json

METRIC_NAMES = (
    "mae",
    "station_score",
    "entry_mae",
    "exit_mae",
    "relative_l1",
    "rmse",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def metric_bundle(prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    """Overall and one-based horizon metrics using the canonical metric function."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.ndim != 4 or prediction.shape != target.shape:
        raise ValueError(
            f"expected matching [window,horizon,station,feature] arrays, got "
            f"{prediction.shape} and {target.shape}"
        )
    return {
        "overall": flow_metrics(prediction, target),
        "horizons": {
            str(horizon + 1): flow_metrics(
                prediction[:, horizon], target[:, horizon]
            )
            for horizon in range(prediction.shape[1])
        },
    }


def paired_gain(
    backbone: dict[str, object], mars: dict[str, object]
) -> dict[str, object]:
    """Error reduction (backbone minus MARS); positive values favor MARS."""
    def difference(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
        return {name: float(left[name] - right[name]) for name in METRIC_NAMES}

    return {
        "overall": difference(backbone["overall"], mars["overall"]),
        "horizons": {
            horizon: difference(values, mars["horizons"][horizon])
            for horizon, values in backbone["horizons"].items()
        },
    }


def summarize_values(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array):
        return {"count": 0, "mean": None, "sd": None}
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else None,
    }


def summarize_bundles(bundles: list[dict[str, object]]) -> dict[str, object]:
    if not bundles:
        return {"overall": {}, "horizons": {}}
    horizons = bundles[0]["horizons"].keys()
    return {
        "overall": {
            name: summarize_values(bundle["overall"][name] for bundle in bundles)
            for name in METRIC_NAMES
        },
        "horizons": {
            horizon: {
                name: summarize_values(
                    bundle["horizons"][horizon][name] for bundle in bundles
                )
                for name in METRIC_NAMES
            }
            for horizon in horizons
        },
    }


def target_indices(
    origins: np.ndarray, history_steps: int, horizon_steps: int
) -> np.ndarray:
    """Map each window origin to zero-based prepared-panel target indices."""
    origins = np.asarray(origins, dtype=np.int64)
    if origins.ndim != 1:
        raise ValueError("origins must be one-dimensional")
    if history_steps < 1 or horizon_steps < 1:
        raise ValueError("history_steps and horizon_steps must be positive")
    return origins[:, None] + int(history_steps) + np.arange(horizon_steps)[None, :]


def _within_day_slots(time_keys: np.ndarray) -> np.ndarray:
    dates = np.asarray(time_keys)[:, 0]
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    bounds = np.append(starts, len(dates))
    slots = np.empty(len(dates), dtype=np.int64)
    for start, end in zip(bounds[:-1], bounds[1:]):
        slots[start:end] = np.arange(end - start)
    return slots


def _date_ordinal(date_value: int) -> int:
    return datetime.strptime(str(int(date_value)), "%Y%m%d").toordinal()


def forecast_time_rows(
    origins: np.ndarray,
    time_keys: np.ndarray,
    *,
    history_steps: int,
    horizon_steps: int,
    slot_minutes: int,
    service_start_minute: int,
) -> dict[str, np.ndarray]:
    """Compute target-end lead times from the end of the last history slot.

    The issue clock is the end of history slot ``origin + history_steps - 1``.
    A horizon's target clock is the end of its target slot. Calendar ordinals,
    rather than a fixed slot delta, account for overnight operating gaps.
    """
    time_keys = np.asarray(time_keys, dtype=np.int64)
    origins = np.asarray(origins, dtype=np.int64)
    targets = target_indices(origins, history_steps, horizon_steps)
    if time_keys.ndim != 2 or time_keys.shape[1] != 2:
        raise ValueError("time_keys must have shape [time,2]")
    if len(origins) and (
        origins.min() < 0 or targets.max() >= len(time_keys)
    ):
        raise IndexError("origin/target index lies outside prepared time_keys")
    slots = _within_day_slots(time_keys)
    ordinals = np.asarray([_date_ordinal(value) for value in time_keys[:, 0]])
    start_minutes = (
        ordinals * 24 * 60
        + int(service_start_minute)
        + slots * int(slot_minutes)
    )
    last_history = origins + int(history_steps) - 1
    issue_minutes = start_minutes[last_history] + int(slot_minutes)
    target_end_minutes = start_minutes[targets] + int(slot_minutes)
    history_crossing = (
        time_keys[origins, 0] != time_keys[last_history, 0]
    )
    target_crossing = (
        time_keys[last_history, 0][:, None] != time_keys[targets, 0]
    )
    return {
        "origins": origins,
        "target_indices": targets,
        "lead_time_minutes": target_end_minutes - issue_minutes[:, None],
        "history_crossing": np.broadcast_to(
            history_crossing[:, None], targets.shape
        ).copy(),
        "target_crossing": target_crossing,
    }


def decomposition_from_scores(
    raw: Iterable[float],
    clipped: Iterable[float],
    mars: Iterable[float],
    *,
    tolerance: float = 1e-12,
) -> dict[str, object]:
    """Sequential raw->clipped->MARS error reductions and their identity check."""
    raw_values = np.asarray(list(raw), dtype=np.float64)
    clipped_values = np.asarray(list(clipped), dtype=np.float64)
    mars_values = np.asarray(list(mars), dtype=np.float64)
    if not (raw_values.shape == clipped_values.shape == mars_values.shape):
        raise ValueError("raw, clipped, and MARS score arrays must have equal shape")
    raw_clipped = raw_values - clipped_values
    clipped_mars = clipped_values - mars_values
    raw_mars = raw_values - mars_values
    identity_error = raw_clipped + clipped_mars - raw_mars
    if not np.all(np.abs(identity_error) <= tolerance):
        raise AssertionError("two-stage decomposition identity failed")
    per_seed = [
        {
            "seed_index": index,
            "backbone_raw": float(raw_values[index]),
            "backbone_clipped": float(clipped_values[index]),
            "mars": float(mars_values[index]),
            "raw_clipped": float(raw_clipped[index]),
            "clipped_mars": float(clipped_mars[index]),
            "raw_mars": float(raw_mars[index]),
            "identity_error": float(identity_error[index]),
        }
        for index in range(len(raw_values))
    ]
    identity = {
        "formula": "(raw-clipped)+(clipped-MARS)=raw-MARS",
        "tolerance": tolerance,
        "max_abs_error": float(np.max(np.abs(identity_error))) if len(identity_error) else 0.0,
        "passed": True,
    }
    return {
        "per_seed": per_seed,
        "summary": {
            "backbone_raw": summarize_values(raw_values),
            "backbone_clipped": summarize_values(clipped_values),
            "mars": summarize_values(mars_values),
            "raw_clipped": summarize_values(raw_clipped),
            "clipped_mars": summarize_values(clipped_mars),
            "raw_mars": summarize_values(raw_mars),
        },
        # Keep the original key while satisfying the reviewer/host schema.
        "identity": identity,
        "identity_check": identity,
    }


@dataclass(frozen=True)
class DumpSpec:
    group: str
    system: str
    backbone: str
    prefix: str
    seeds: tuple[int, ...]
    checkpoint_pattern: str
    required: bool = False

    def checkpoint(self, seed: int) -> str:
        return self.checkpoint_pattern.format(seed=seed)


DUMP_SPECS = (
    DumpSpec("agcrn_shanghai", "shanghai", "agcrn", "agcrn_shanghai", (1, 2, 3, 4, 5), "checkpoints/mars_flow_agcrn_shanghai_seed{seed}.pt", True),
    DumpSpec("agcrn_hangzhou", "hangzhou", "agcrn", "agcrn_hangzhou", (1, 2, 3), "checkpoints/mars_flow_agcrn_hangzhou_seed{seed}.pt", True),
    DumpSpec("agcrn_hangzhou_supplemental", "hangzhou", "agcrn", "agcrn_hangzhou", (4, 5), "checkpoints/mars_flow_base_hangzhou_seed{seed}.pt"),
    DumpSpec("gwnet_shanghai", "shanghai", "gwnet", "gwnet_shanghai", (1, 2, 3), "checkpoints/mars_flow_gwnet_shanghai_seed{seed}.pt"),
    DumpSpec("mtgnn_shanghai", "shanghai", "mtgnn", "mtgnn_shanghai", (1, 2, 3), "checkpoints/mars_flow_mtgnn_shanghai_seed{seed}.pt"),
    DumpSpec("staeformer_shanghai", "shanghai", "staeformer", "staeformer_shanghai", (1, 2, 3), "checkpoints/mars_flow_staeformer_shanghai_seed{seed}.pt"),
    DumpSpec("staeformer_hangzhou", "hangzhou", "staeformer", "staeformer_hangzhou", (1, 2, 3), "checkpoints/mars_flow_staeformer_hangzhou_seed{seed}.pt"),
    DumpSpec("staeformer_pg_shanghai", "shanghai", "staeformer_panel_global", "staeformer_pg_shanghai", (1, 2, 3), "checkpoints/mars_flow_staeformer_pg_shanghai_seed{seed}.pt"),
    DumpSpec("stgcn_shanghai", "shanghai", "stgcn", "stgcn_shanghai", (1, 2, 3), "checkpoints/mars_flow_stgcn_shanghai_seed{seed}.pt"),
    DumpSpec("stgcn_hangzhou", "hangzhou", "stgcn", "stgcn_hangzhou", (1, 2, 3), "checkpoints/mars_flow_stgcn_hangzhou_seed{seed}.pt"),
)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        # Released checkpoints/preds may be symlinks; retain the logical path.
        return str(path)


def _load_run(
    repository_root: Path,
    spec: DumpSpec,
    seed: int,
    data,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    source = repository_root / "outputs" / "preds" / f"{spec.prefix}_seed{seed}.npz"
    checkpoint = repository_root / spec.checkpoint(seed)
    with np.load(source, allow_pickle=False) as payload:
        required = {"prediction", "backbone", "target", "origins"}
        if not required <= set(payload.files):
            raise ValueError(f"{source} lacks arrays {sorted(required - set(payload.files))}")
        prediction = np.asarray(payload["prediction"], dtype=np.float32)
        backbone = np.asarray(payload["backbone"], dtype=np.float32)
        target = np.asarray(payload["target"], dtype=np.float32)
        origins = np.asarray(payload["origins"], dtype=np.int64)
    if not (prediction.shape == backbone.shape == target.shape):
        raise ValueError(f"prediction/backbone/target shapes differ in {source}")
    indices = target_indices(origins, 12, target.shape[1])
    expected = data.values[indices]
    if not np.array_equal(target, expected):
        raise ValueError(f"NPZ origins/target do not match prepared data for {source}")
    bundles = {
        "mars": metric_bundle(prediction, target),
        "backbone_raw": metric_bundle(backbone, target),
        "backbone_clipped": metric_bundle(np.clip(backbone, 0.0, None), target),
    }
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    reference = float(checkpoint_data["summary"]["test_metrics"]["station_score"])
    recomputed = float(bundles["mars"]["overall"]["station_score"])
    reference_delta = recomputed - reference
    if abs(reference_delta) >= 1e-3:
        raise ValueError(
            f"NPZ/checkpoint station_score mismatch for {source}: {reference_delta}"
        )
    run = {
        "seed": seed,
        "source": _relative(source, repository_root),
        "checkpoint": spec.checkpoint(seed),
        "reference_station_score": reference,
        "reference_delta": reference_delta,
        **bundles,
        "paired_gain": {
            "raw_minus_mars": paired_gain(bundles["backbone_raw"], bundles["mars"]),
            "clipped_minus_mars": paired_gain(bundles["backbone_clipped"], bundles["mars"]),
        },
    }
    arrays = {
        "prediction": prediction,
        "backbone": backbone,
        "target": target,
        "origins": origins,
    }
    return run, arrays


def build_existing_runs_metrics(
    repository_root: Path,
) -> tuple[dict[str, object], dict[str, list[dict[str, object]]], list[str]]:
    prepared = {
        "shanghai": load_prepared_data(repository_root / "data/metroflow.npz"),
        "hangzhou": load_prepared_data(repository_root / "data/hz_metroflow.npz"),
    }
    groups: dict[str, object] = {}
    lead_runs: dict[str, list[dict[str, object]]] = {}
    inputs: list[str] = []
    exclusions: list[dict[str, object]] = []
    parity = _read_json(repository_root / "outputs/round1/json/parity_report.json")
    parity_passed = {
        run["checkpoint"] for run in parity["runs"] if run["status"] == "OK"
    }
    nondeterministic_checkpoints = {
        run["checkpoint"]: run["reason"]
        for run in parity.get("nondeterministic_omissions", [])
    }
    for spec in DUMP_SPECS:
        runs: list[dict[str, object]] = []
        arrays_by_seed: dict[int, dict[str, np.ndarray]] = {}
        for seed in spec.seeds:
            source = repository_root / "outputs/preds" / f"{spec.prefix}_seed{seed}.npz"
            checkpoint_relative = spec.checkpoint(seed)
            if checkpoint_relative not in parity_passed:
                reason = (
                    nondeterministic_checkpoints[checkpoint_relative]
                    if checkpoint_relative in nondeterministic_checkpoints
                    else "checkpoint absent from formal parity OK set"
                )
                exclusions.append(
                    {
                        "source": _relative(source, repository_root),
                        "checkpoint": checkpoint_relative,
                        "reason": reason,
                    }
                )
                continue
            if not source.exists():
                if spec.required and seed <= 3:
                    raise FileNotFoundError(f"required prediction dump missing: {source}")
                exclusions.append({"source": _relative(source, repository_root), "reason": "file not present"})
                continue
            try:
                run, arrays = _load_run(repository_root, spec, seed, prepared[spec.system])
            except Exception as error:
                if spec.required:
                    raise
                exclusions.append({"source": _relative(source, repository_root), "reason": str(error)})
                continue
            runs.append(run)
            arrays_by_seed[seed] = arrays
            inputs.extend([run["source"], run["checkpoint"]])
        if not runs:
            continue
        groups[spec.group] = {
            "system": spec.system,
            "backbone": spec.backbone,
            "dump_prefix": f"outputs/preds/{spec.prefix}_seed<seed>.npz",
            "seeds": [run["seed"] for run in runs],
            "runs": runs,
            "mean_sd": {
                model: summarize_bundles([run[model] for run in runs])
                for model in ("mars", "backbone_raw", "backbone_clipped")
            },
            "paired_gain_mean_sd": {
                basis: summarize_bundles([run["paired_gain"][basis] for run in runs])
                for basis in ("raw_minus_mars", "clipped_minus_mars")
            },
        }
        if spec.group in {"agcrn_shanghai", "agcrn_hangzhou"}:
            primary_seeds = set(spec.seeds if spec.group == "agcrn_shanghai" else (1, 2, 3))
            lead_runs[spec.group] = [
                {"run": run, "arrays": arrays_by_seed[int(run["seed"])]}
                for run in runs
                if int(run["seed"]) in primary_seeds
            ]
    report = {
        "protocol": {
            "metrics": "mars_flow.metrics.flow_metrics on native-count arrays; no MAPE",
            "horizons": "one-based h=1/2/3 slices of [window,horizon,station,feature]",
            "backbone_raw": "unmodified NPZ backbone array",
            "backbone_clipped": "NPZ backbone clipped at zero before scoring",
            "paired_gain": "backbone metric minus paired MARS metric; positive is an error reduction",
            "mean_sd": "unweighted across per-run metrics; sample SD (ddof=1)",
            "source_validation": "only formal parity-OK checkpoints; NPZ origins->targets must exactly match prepared values and MARS station_score must match checkpoint within 1e-3",
            "nondeterministic_exclusions": "MTGNN runs are not read or scored; see parity_report.nondeterministic_omissions",
        },
        "groups": groups,
        "exclusions": exclusions,
    }
    return report, lead_runs, inputs


def _clock_value_minutes(value: int) -> int:
    hour, minute, second = value // 10000, (value // 100) % 100, value % 100
    return hour * 60 + minute + (1 if second >= 30 else 0)


def validate_shanghai_clock(raw_path: Path, time_keys: np.ndarray) -> dict[str, object]:
    frame = pd.read_csv(
        raw_path,
        usecols=["date", "timeslot", "startTime", "endTime"],
        skipinitialspace=True,
    ).drop_duplicates()
    frame = frame.sort_values(["date", "timeslot"]).reset_index(drop=True)
    raw_keys = frame[["date", "timeslot"]].to_numpy(dtype=np.int64)
    if not np.array_equal(raw_keys, time_keys):
        raise ValueError("raw MetroFlow clock keys do not match prepared time_keys")
    frame["within_day"] = frame.groupby("date").cumcount()
    if not np.array_equal(frame["within_day"].to_numpy(), _within_day_slots(time_keys)):
        raise ValueError("raw within-day positions are inconsistent")
    if not bool((frame["timeslot"] % 102 == frame["within_day"]).all()):
        raise ValueError("Shanghai global timeslot is not within-day slot modulo 102")
    starts = frame.groupby("within_day")["startTime"].nunique()
    ends = frame.groupby("within_day")["endTime"].nunique()
    if not bool(((starts == 1) & (ends == 1)).all()):
        raise ValueError("Shanghai slot clock changes across service dates")
    slot_clock = frame.groupby("within_day")[["startTime", "endTime"]].first()
    start_minutes = np.asarray([_clock_value_minutes(int(v)) for v in slot_clock["startTime"]])
    end_minutes = np.asarray([_clock_value_minutes(int(v)) for v in slot_clock["endTime"]])
    if not (
        len(slot_clock) == 102
        and np.all(end_minutes - start_minutes == 10)
        and np.all(np.diff(start_minutes) == 10)
        and np.all(start_minutes[1:] == end_minutes[:-1])
        and start_minutes[0] == 360
        and end_minutes[-1] == 1380
    ):
        raise ValueError("Shanghai clock is not contiguous 06:00-23:00 10-minute slots")
    return {
        "source": str(raw_path),
        "slots_per_day": 102,
        "slot_minutes": 10,
        "service_start_minute": 360,
        "service_end_minute": 1380,
        "global_slot_rule": "within_day_slot = timeslot % 102 (verified for all 12,546 keys)",
        "overnight_gap_minutes": 420,
        "validation": "raw startTime/endTime unique per within-day slot and exactly match prepared keys",
    }


def validate_hangzhou_clock(raw_path: Path, time_keys: np.ndarray) -> dict[str, object]:
    frame = pd.read_csv(
        raw_path, usecols=["date", "timeslot"], skipinitialspace=True
    ).drop_duplicates().sort_values(["date", "timeslot"])
    if not np.array_equal(frame.to_numpy(dtype=np.int64), time_keys):
        raise ValueError("raw HZMetro keys do not match prepared time_keys")
    _, counts = np.unique(time_keys[:, 0], return_counts=True)
    if not np.all(counts == 144) or time_keys[:, 1].max() != 143:
        raise ValueError("HZMetro is not a complete 144-slot panel")
    return {
        "source": str(raw_path),
        "slots_per_day": 144,
        "slot_minutes": 10,
        "service_start_minute": 0,
        "service_end_minute": 1440,
        "encoding": "date plus zero-based slot; complete 144-slot day gives 24*60/144=10 minutes and no operating gap",
        "validation": "raw date/timeslot keys exactly match prepared data; 144 slots on every date",
    }


def _stratified_metrics(
    arrays: dict[str, np.ndarray], times: dict[str, np.ndarray]
) -> dict[str, object]:
    prediction = arrays["prediction"]
    backbone = arrays["backbone"]
    target = arrays["target"]
    result: dict[str, object] = {}
    for horizon in range(target.shape[1]):
        history = times["history_crossing"][:, horizon]
        target_cross = times["target_crossing"][:, horizon]
        masks = {
            "all": np.ones(len(target), dtype=bool),
            "same_service_day_no_crossing": ~(history | target_cross),
            "history_crossing": history,
            "target_crossing": target_cross,
            "any_crossing": history | target_cross,
            "history_crossing_only": history & ~target_cross,
            "target_crossing_only": target_cross & ~history,
            "history_and_target_crossing": history & target_cross,
        }
        horizon_rows: dict[str, object] = {}
        for name, mask in masks.items():
            count = int(mask.sum())
            row: dict[str, object] = {
                "window_count": count,
                "lead_time_minutes": summarize_values(
                    times["lead_time_minutes"][mask, horizon].tolist()
                ),
            }
            if count:
                bundles = {
                    "mars": metric_bundle(prediction[mask, horizon:horizon + 1], target[mask, horizon:horizon + 1]),
                    "backbone_raw": metric_bundle(backbone[mask, horizon:horizon + 1], target[mask, horizon:horizon + 1]),
                    "backbone_clipped": metric_bundle(np.clip(backbone[mask, horizon:horizon + 1], 0.0, None), target[mask, horizon:horizon + 1]),
                }
                row.update({model: values["overall"] for model, values in bundles.items()})
                row["paired_gain"] = {
                    "raw_minus_mars": paired_gain(bundles["backbone_raw"], bundles["mars"])["overall"],
                    "clipped_minus_mars": paired_gain(bundles["backbone_clipped"], bundles["mars"])["overall"],
                }
            horizon_rows[name] = row
        result[str(horizon + 1)] = horizon_rows
    return result


def build_leadtime_gap(
    repository_root: Path,
    lead_runs: dict[str, list[dict[str, object]]],
) -> tuple[dict[str, object], list[str]]:
    configurations = {
        "agcrn_shanghai": {
            "system": "shanghai",
            "prepared": "data/metroflow.npz",
            "raw": "data/raw/MetroFlow/metroData_InOutFlow.csv",
        },
        "agcrn_hangzhou": {
            "system": "hangzhou",
            "prepared": "data/hz_metroflow.npz",
            "raw": "data/raw/HZMetro/metroData_InOutFlow.csv",
        },
    }
    systems: dict[str, object] = {}
    inputs: list[str] = []
    for group, config in configurations.items():
        data = load_prepared_data(repository_root / str(config["prepared"]))
        raw_path = repository_root / str(config["raw"])
        clock = (
            validate_shanghai_clock(raw_path, data.time_keys)
            if config["system"] == "shanghai"
            else validate_hangzhou_clock(raw_path, data.time_keys)
        )
        clock["source"] = str(config["raw"])
        runs: list[dict[str, object]] = []
        for item in lead_runs[group]:
            run = item["run"]
            arrays = item["arrays"]
            times = forecast_time_rows(
                arrays["origins"],
                data.time_keys,
                history_steps=12,
                horizon_steps=3,
                slot_minutes=int(clock["slot_minutes"]),
                service_start_minute=int(clock["service_start_minute"]),
            )
            runs.append(
                {
                    "seed": run["seed"],
                    "source": run["source"],
                    "origins_range": [int(arrays["origins"].min()), int(arrays["origins"].max())],
                    "strata_by_horizon": _stratified_metrics(arrays, times),
                }
            )
        systems[str(config["system"])] = {
            "group": group,
            "seeds": [run["seed"] for run in runs],
            "clock": clock,
            "runs": runs,
        }
        inputs.extend([str(config["prepared"]), str(config["raw"])])
    report = {
        "protocol": {
            "origin_to_target": "target_index[h] = origin + history_steps + (h-1), history_steps=12",
            "forecast_issue_time": "end of the final observed history slot (origin+11)",
            "target_time": "end of the forecast target slot; same-service-day lead times are therefore 10/20/30 minutes for h=1/2/3",
            "history_crossing": "calendar date at origin differs from date at final history slot",
            "target_crossing": "calendar date at final history slot differs from target date",
            "same_service_day_no_crossing": "neither history_crossing nor target_crossing",
            "overnight": "lead minutes use calendar ordinals and raw/validated slot clocks, including non-operating gaps",
            "statistics": "descriptive window-level aggregates only; small strata have no significance test",
        },
        "systems": systems,
    }
    return report, inputs


def build_decomposition(repository_root: Path) -> tuple[dict[str, object], list[str]]:
    systems: dict[str, object] = {}
    inputs: list[str] = []
    for system in ("shanghai", "hangzhou"):
        relative = f"outputs/primary_analysis_{system}.json"
        source = _read_json(repository_root / relative)
        scores = source["scores"]
        result = decomposition_from_scores(
            scores["backbone_raw"]["per_seed"],
            scores["backbone_clipped"]["per_seed"],
            scores["mars"]["per_seed"],
        )
        for row, seed in zip(result["per_seed"], source["seeds"]):
            row["seed"] = seed
        result["source"] = relative
        result["source_seeds"] = source["seeds"]
        result["source_mean_crosscheck"] = {
            "raw_clipped": result["summary"]["raw_clipped"]["mean"] - source["clip_only"]["mean"],
            "clipped_mars": result["summary"]["clipped_mars"]["mean"] - source["reduction_clipped_basis"]["mean"],
            "raw_mars": result["summary"]["raw_mars"]["mean"] - source["reduction_raw_basis"]["mean"],
        }
        systems[system] = result
        inputs.append(relative)
    return {
        "protocol": {
            "units": "station_score points; reductions are backbone error minus downstream error",
            "sequence": "raw backbone -> non-negative clipped backbone -> MARS",
            "raw_clipped": "clipping-only sequential contribution",
            "clipped_mars": "MARS contribution on the clipped basis",
            "raw_mars": "total reduction on the raw basis; not the clipped-basis headline",
            "identity_tolerance": 1e-12,
        },
        "systems": systems,
    }, inputs


def _git(repository_root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repository_root, text=True).strip()


def _source_diff_hash(repository_root: Path) -> str:
    digest = hashlib.sha256()
    tracked_diff = subprocess.check_output(
        ["git", "diff", "--binary", "--", "."], cwd=repository_root
    )
    digest.update(tracked_diff)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "*.py"],
        cwd=repository_root,
        text=True,
    ).splitlines()
    for relative in sorted(untracked):
        path = repository_root / relative
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _file_record(repository_root: Path, relative: str) -> dict[str, object]:
    path = repository_root / relative
    if not path.exists():
        return {"path": relative, "missing": True}
    stat = path.stat()
    return {
        "path": relative,
        "size_bytes": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
    }


def _command_key(command: object) -> str:
    """Deduplicate argv and shell spellings of the same recorded execution."""
    tokens = shlex.split(command) if isinstance(command, str) else [str(token) for token in command] if isinstance(command, list) else []
    for index, token in enumerate(tokens):
        module = None
        arguments: list[str] = []
        if token == "-m" and index + 1 < len(tokens):
            module = tokens[index + 1].rsplit(".", 1)[-1]
            arguments = tokens[index + 2:]
        elif token.endswith(".py"):
            module = Path(token).stem
            arguments = tokens[index + 1:]
        if module is not None:
            return json.dumps([module, arguments])
    return json.dumps(command, sort_keys=True) if not isinstance(command, str) else command


def _command_input_paths(
    repository_root: Path, command: object
) -> set[str]:
    """Recover existing input paths from command arguments, excluding outputs."""
    if isinstance(command, str):
        tokens = shlex.split(command)
    elif isinstance(command, list):
        tokens = [str(token) for token in command]
    else:
        return set()
    output_flags = {"--output", "--output-dir", "--dump-dir", "--metrics"}
    paths: set[str] = set()
    skip_next = False
    checkpoint_arguments = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        if token in output_flags:
            skip_next = True
            continue
        if token == "--checkpoints":
            checkpoint_arguments = True
            continue
        if token.startswith("--"):
            checkpoint_arguments = False
            continue
        if checkpoint_arguments:
            candidate = Path("checkpoints") / token
            if (repository_root / candidate).exists():
                paths.add(str(candidate))
            continue
        candidate = Path(token)
        if not candidate.exists() and not (repository_root / candidate).exists():
            continue
        resolved = candidate if candidate.is_absolute() else repository_root / candidate
        if resolved.is_file() and resolved.suffix in {".json", ".npz", ".pt", ".yaml", ".csv"}:
            paths.add(_relative(resolved, repository_root))
    return paths


def _diagnostic_command_records(
    repository_root: Path, output_dir: Path
) -> list[dict[str, object]]:
    """Known diagnostics whose original invocation was not persisted."""
    rows: list[dict[str, object]] = []
    diagnostics = (
        (
            "mtgnn_batch_diagnostic",
            output_dir / "smoke/mtgnn_batch_parity.json",
            output_dir / "logs/mtgnn_batch_smoke.log",
            "diagnostic array and log contain observations but no invoking shell command",
        ),
        (
            "legacy_temporal_dump_report",
            output_dir / "smoke/preds/temporal_only_dump_report.json",
            None,
            "the pre-existing one-seed dump report has no command metadata; the later five-seed parity command is recorded separately",
        ),
    )
    for name, source, log, reason in diagnostics:
        if not source.exists():
            continue
        rows.append(
            {
                "name": name,
                "command": "unknown",
                "command_status": "unknown",
                "execution_status": "not_recorded",
                "unknown_reason": reason,
                "source": _relative(source, repository_root),
                "log": _relative(log, repository_root) if log and log.exists() else None,
            }
        )
    return rows


def collect_batch_provenance(
    repository_root: Path,
    output_dir: Path,
    *,
    base_inputs: Iterable[str],
    parity: dict[str, object],
    robustness: dict[str, object],
    current_command: list[str],
    current_started_at: str,
    experiment_commands: list[str],
) -> tuple[list[dict[str, object]], set[str], dict[str, object]]:
    inputs = set(base_inputs)
    commands: list[dict[str, object]] = []
    components: dict[str, object] = {}
    seen: dict[str, dict[str, object]] = {}

    def add_input(path: str) -> None:
        if (repository_root / path).exists() or Path(path).is_absolute():
            inputs.add(path)

    def add_command(
        name: str,
        command: object,
        source: str | None,
        *,
        metadata: dict[str, object] | None = None,
        execution_status: str = "not_recorded",
        log: str | None = None,
        deduplicate: bool = True,
    ) -> None:
        key = _command_key(command)
        if deduplicate and key in seen:
            row = seen[key]
            if source and source != row.get("source"):
                row.setdefault("additional_sources", []).append(source)
            if log and not row.get("log"):
                row["log"] = log
            return
        row: dict[str, object] = {
            "name": name,
            "command": command,
            "command_status": "recorded",
            "execution_status": execution_status,
            "source": source,
            "log": log,
        }
        if log:
            add_input(log)
        if source:
            add_input(source)
        inputs.update(_command_input_paths(repository_root, command))
        if metadata:
            row["device"] = metadata.get("device", "cpu/report")
            components[name] = metadata
        commands.append(row)
        seen[key] = row

    # Structured dependencies read by parity, including every diagnostic source.
    for run in parity.get("runs", []):
        add_input(str(run["checkpoint"]))
    for run in parity.get("nondeterministic_omissions", []):
        add_input(str(run["checkpoint"]))
        for observation in run.get("observations", []):
            add_input(str(observation["source"]))
    parity_config = {
        "shanghai": "configs/agcrn_shanghai.yaml",
        "hangzhou": "configs/agcrn_hangzhou.yaml",
    }
    for run in parity.get("runs", []):
        if run.get("system") in parity_config:
            add_input(parity_config[str(run["system"])])
    robustness_inputs = robustness.get("inputs", {})
    for key in ("config", "prepared_data"):
        if key in robustness_inputs:
            add_input(str(robustness_inputs[key]))
    add_input("outputs/round1/json/parity_report.json")
    add_input("outputs/round1/json/robustness_study_fixed.json")

    # Every stored command is discovered from artifact metadata, not a curated list.
    for path in sorted(output_dir.rglob("*.json")):
        try:
            payload = _read_json(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict) or "command" not in metadata:
            continue
        relative = _relative(path, repository_root)
        execution_status = "completed"
        if "summary" in payload and payload["summary"].get("mismatch_count", 0):
            execution_status = "failed_parity_gate"
        log_candidates = {
            "parity_initial_full.json": "outputs/round1/logs/parity_full.log",
            "parity_report.json": "outputs/round1/logs/parity_full_stratified.log",
            "parity_smoke.json": "outputs/round1/logs/parity_smoke.log",
            "robustness_smoke.json": "outputs/round1/logs/robustness_smoke.log",
            "robustness_paired_smoke.json": "outputs/round1/logs/robustness_paired_smoke.log",
            "robustness_unpaired_review.json": "outputs/round1/logs/robustness_fixed.log",
            "robustness_study_fixed.json": "outputs/round1/logs/robustness_paired_fixed.log",
        }
        log = log_candidates.get(path.name)
        if log and not (repository_root / log).exists():
            log = None
        add_command(
            relative,
            metadata["command"],
            relative,
            metadata=metadata,
            execution_status=execution_status,
            log=log,
        )

    # Command journals record exact compound gates and their actual outcomes.
    for path in sorted((output_dir / "logs").glob("*.command.json")):
        payload = _read_json(path)
        if "command" not in payload:
            continue
        relative = _relative(path, repository_root)
        add_command(
            str(payload.get("name", path.stem)),
            payload["command"],
            relative,
            execution_status=str(payload.get("execution_status", "not_recorded")),
            log=str(payload["log"]) if payload.get("log") else None,
            deduplicate=False,
        )

    # Recover legacy commands only when they were actually persisted previously.
    previous_manifest = output_dir / "smoke/batch1_manifest_pre_review.json"
    if previous_manifest.exists():
        previous = _read_json(previous_manifest)
        previous_relative = _relative(previous_manifest, repository_root)
        for index, command in enumerate(previous.get("commands", [])):
            add_command(
                f"legacy_manifest_command_{index + 1}",
                command,
                previous_relative,
            )
    for index, command in enumerate(experiment_commands):
        add_command(f"cli_supplemental_command_{index + 1}", command, None)

    # The current report invocation is recorded directly from sys.argv.
    current_metadata = {
        "command": current_command,
        "device": "cpu/report",
        "started_at": current_started_at,
    }
    add_command(
        "round1_report_current",
        current_command,
        None,
        metadata=current_metadata,
        execution_status="running_at_manifest_build",
    )
    diagnostics = _diagnostic_command_records(repository_root, output_dir)
    for row in diagnostics:
        add_input(str(row["source"]))
        if row.get("log"):
            add_input(str(row["log"]))
    commands.extend(diagnostics)
    return commands, inputs, components


def build_manifest(
    repository_root: Path,
    *,
    output_dir: Path,
    inputs: Iterable[str],
    experiment_commands: list[str],
    started_at: str,
    started: float,
) -> dict[str, object]:
    parity_path = output_dir / "json/parity_report.json"
    robustness_path = output_dir / "json/robustness_study_fixed.json"
    parity = _read_json(parity_path)
    robustness = _read_json(robustness_path)
    current_command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    commands, collected_inputs, component_timing = collect_batch_provenance(
        repository_root,
        output_dir,
        base_inputs=inputs,
        parity=parity,
        robustness=robustness,
        current_command=current_command,
        current_started_at=started_at,
        experiment_commands=experiment_commands,
    )
    input_paths = sorted(collected_inputs)
    output_paths = sorted(
        str(path.relative_to(repository_root))
        for path in output_dir.rglob("*")
        if path.is_file()
    )
    manifest_relative = str((output_dir / "json/batch1_manifest.json").relative_to(repository_root))
    if manifest_relative not in output_paths:
        output_paths.append(manifest_relative)
        output_paths.sort()
    ended_at = _utc_now()
    batch_started_at = min(
        [started_at]
        + [row["started_at"] for row in component_timing.values()]
    )
    batch_elapsed = (
        datetime.fromisoformat(ended_at) - datetime.fromisoformat(batch_started_at)
    ).total_seconds()
    return {
        "protocol": "Round-1 Batch 1; inference/read-only recomputation only; no training or manuscript writes",
        "git": {
            "branch": _git(repository_root, "branch", "--show-current"),
            "head": _git(repository_root, "rev-parse", "HEAD"),
            "code_diff_sha256": _source_diff_hash(repository_root),
            "diff_hash_scope": "tracked git diff under code/MARS-Flow plus all untracked Python source bytes",
        },
        "environment": {
            "interpreter": sys.executable,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_device_0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "report_device_note": "the no-training report runs on CPU; actual inference devices are recorded per command and under timing.components",
            "recorded_inference_devices": sorted(
                {
                    str(row["device"])
                    for row in commands
                    if row.get("device") and row["device"] != "cpu/report"
                }
            ),
            "python_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        },
        "commands": commands,
        "provenance_summary": {
            "command_count": len(commands),
            "recorded_command_count": sum(row["command_status"] == "recorded" for row in commands),
            "unknown_command_count": sum(row["command_status"] == "unknown" for row in commands),
            "input_count": len(input_paths),
            "collection": "automatic from artifact metadata.commands, parity dependencies, command arguments, prior persisted manifest, and command journals",
        },
        "inputs": [_file_record(repository_root, relative) for relative in input_paths],
        "seeds": {
            "parity": sorted({run["seed"] for run in parity["runs"] if run["seed"] is not None}),
            "robustness": robustness.get("seeds", [1, 2, 3, 4, 5]),
            "existing_runs": {name: group["seeds"] for name, group in _read_json(output_dir / "json/existing_runs_metrics.json")["groups"].items()},
        },
        "outputs": output_paths,
        "timing": {
            "batch1_started_at": batch_started_at,
            "batch1_ended_at": ended_at,
            "batch1_elapsed_seconds": batch_elapsed,
            "report_started_at": started_at,
            "report_ended_at": ended_at,
            "report_duration_seconds": time.perf_counter() - started,
            "components": component_timing,
        },
        "parity_summary": parity["summary"],
        "limitations": {
            "nondeterministic_omissions": parity.get("nondeterministic_omissions", []),
            "mtgnn_evaluation_protocol": {
                "status": "unresolved_random_dynamic_graph_evaluation_protocol_cpu_and_gpu",
                "root_cause": "third_party/MTGNN/layer.py:187 uses eval-time torch.rand_like tie-breaking; saturated tied edges produce different per-batch graphs on CPU and GPU",
                "reference_limitation": "checkpoint reference is one post-training draw without saved RNG state, so exact replay is unavailable",
                "rejected_fix": "deleting rand is invalid because it creates a low-index degenerate graph",
                "future_protocol": "separate fixed-draw-seed multi-draw Monte Carlo evaluation with one graph shared across the full batch per draw; not implemented in Batch 1",
            },
            "downstream_scope": "robustness and all no-training recomputations use parity-OK inputs only; MTGNN remains an unresolved independent evaluation-protocol investigation item",
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/round1"))
    parser.add_argument(
        "--experiment-command",
        action="append",
        default=[],
        help="actual already-run smoke/parity/robustness/test command for the manifest",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    started_at = _utc_now()
    started = time.perf_counter()
    repository_root = Path(__file__).resolve().parents[1]
    output_dir = resolve_path(repository_root, args.output_dir)
    round1_root = repository_root / "outputs/round1"
    if output_dir != round1_root and round1_root not in output_dir.parents:
        raise ValueError("all report outputs must remain under outputs/round1")
    json_dir = output_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    parity_path = json_dir / "parity_report.json"
    parity = _read_json(parity_path)
    if parity["summary"]["checked_count"] <= 0 or parity["summary"]["mismatch_count"] != 0:
        raise RuntimeError(
            "parity gate blocks formal recomputation: "
            f"{parity['summary']}"
        )

    existing, lead_runs, existing_inputs = build_existing_runs_metrics(repository_root)
    save_json(json_dir / "existing_runs_metrics.json", existing)
    print(f"wrote {json_dir / 'existing_runs_metrics.json'}", flush=True)

    leadtime, lead_inputs = build_leadtime_gap(repository_root, lead_runs)
    save_json(json_dir / "leadtime_gap.json", leadtime)
    print(f"wrote {json_dir / 'leadtime_gap.json'}", flush=True)

    decomposition, decomposition_inputs = build_decomposition(repository_root)
    save_json(json_dir / "decomposition.json", decomposition)
    print(f"wrote {json_dir / 'decomposition.json'}", flush=True)

    manifest = build_manifest(
        repository_root,
        output_dir=output_dir,
        inputs=[*existing_inputs, *lead_inputs, *decomposition_inputs],
        experiment_commands=args.experiment_command,
        started_at=started_at,
        started=started,
    )
    save_json(json_dir / "batch1_manifest.json", manifest)
    print(f"wrote {json_dir / 'batch1_manifest.json'}", flush=True)


def resolve_path(repository_root: Path, value: Path) -> Path:
    return value if value.is_absolute() else repository_root / value


if __name__ == "__main__":
    main()
