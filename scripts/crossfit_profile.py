"""Run and audit the independent R2-5 crossfit_profile experiment arm."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.crossfit import (
    PROFILE_PROTOCOL,
    checkpoint_evaluation_reliability,
    make_crossfit_folds,
    profile_metadata,
    validate_checkpoint_internal_consistency,
)
from mars_flow.metrics import flow_metrics
from mars_flow.utils import load_config, save_json
from scripts.paired_analysis import _hierarchical_bootstrap
from scripts.round1_provenance import code_diff_sha256, file_sha256
from scripts.train_mars_flow import validate_head_artifacts

REPO = Path(__file__).resolve().parents[1]
WORKTREE = REPO.parents[1]
ARM = "crossfit_profile"
SEEDS = {"shanghai": [1, 2, 3, 4, 5], "hangzhou": [1, 2, 3]}
RNG_SEED = 20260916
PARITY_TOLERANCE = 1e-3
REPORT_PATH = Path("outputs/round1/json/crossfit_vs_in_sample.json")
MANIFEST_PATH = Path("outputs/round1/json/crossfit_profile_manifest.json")
COMMAND_PATH = Path("outputs/round1/logs/crossfit_profile/formal_commands.json")
DIFF_PATH = Path("outputs/round1/logs/crossfit_profile/code.diff")
STATUS_PATH = Path("outputs/round1/logs/crossfit_profile/status.json")
QUEUE_LOG_PATH = Path("outputs/round1/logs/crossfit_profile/formal_queue.log")
TOTAL_PIPELINE_STEPS = 26  # 24 per-run jobs, followed by analysis and manifest.


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tag(system: str) -> str:
    return f"crossfit_profile_agcrn_{system}"


def _config(system: str) -> str:
    return f"configs/agcrn_{system}.yaml"


def _paths(system: str, seed: int, *, smoke: bool = False) -> dict[str, str]:
    tag = _tag(system)
    root = (
        Path("outputs/round1/smoke/crossfit_profile")
        if smoke else Path("outputs/round1")
    )
    return {
        "checkpoint": str(root / "checkpoints/crossfit_profile" / f"{tag}_seed{seed}.pt")
        if not smoke else str(root / "checkpoints" / f"{tag}_seed{seed}.pt"),
        "metrics": str(root / "metrics/crossfit_profile" / f"{tag}_seed{seed}.json")
        if not smoke else str(root / "metrics" / f"{tag}_seed{seed}.json"),
        "evaluation": str(root / "metrics/crossfit_profile" / f"{tag}_seed{seed}.evaluate.json")
        if not smoke else str(root / "metrics" / f"{tag}_seed{seed}.evaluate.json"),
        "dump": str(root / "preds/crossfit_profile" / f"{tag}_seed{seed}.npz")
        if not smoke else str(root / "preds" / f"{tag}_seed{seed}.npz"),
        "dump_report": str(root / "preds/crossfit_profile" / f"{tag}_seed{seed}_dump_report.json")
        if not smoke else str(root / "preds" / f"{tag}_seed{seed}_dump_report.json"),
        "backbone": f"checkpoints/agcrn_{system}_seed{seed}.pt",
        "base_checkpoint": f"checkpoints/mars_flow_agcrn_{system}_seed{seed}.pt",
        "base_dump": f"outputs/preds/agcrn_{system}_seed{seed}.npz",
        "config": _config(system),
    }


@dataclass(frozen=True)
class Job:
    name: str
    command: list[str]
    log: str
    outputs: list[str]
    gpu: int
    system: str
    seed: int
    phase: str


def training_job(system: str, seed: int, gpu: int) -> Job:
    paths = _paths(system, seed)
    name = f"train_{_tag(system)}_seed{seed}"
    cache = f"outputs/round1/cache/od_prior_{'metroflow' if system == 'shanghai' else 'hz_metroflow'}.npz"
    return Job(
        name=name,
        command=[
            sys.executable, "train.py", "--config", paths["config"],
            "--seed", str(seed), "--variant", ARM,
            "--backbone-checkpoint", paths["backbone"],
            "--checkpoint", paths["checkpoint"], "--metrics", paths["metrics"],
            "--od-cache", cache,
        ],
        log=f"outputs/round1/logs/crossfit_profile/jobs/{name}.log",
        outputs=[paths["checkpoint"], paths["metrics"]], gpu=gpu,
        system=system, seed=seed, phase="training",
    )


def evaluation_job(system: str, seed: int, gpu: int) -> Job:
    paths = _paths(system, seed)
    name = f"evaluate_{_tag(system)}_seed{seed}"
    return Job(
        name=name,
        command=[
            sys.executable, "scripts/evaluate.py", "--config", paths["config"],
            "--checkpoint", paths["checkpoint"], "--output", paths["evaluation"],
        ],
        log=f"outputs/round1/logs/crossfit_profile/jobs/{name}.log",
        outputs=[paths["evaluation"]], gpu=gpu,
        system=system, seed=seed, phase="evaluation",
    )


def dump_job(system: str, seed: int, gpu: int) -> Job:
    paths = _paths(system, seed)
    name = f"dump_{_tag(system)}_seed{seed}"
    return Job(
        name=name,
        command=[
            sys.executable, "scripts/dump_test_predictions.py",
            "--config", paths["config"], "--seeds", str(seed),
            "--checkpoint-pattern", paths["checkpoint"],
            "--output-dir", str(Path(paths["dump"]).parent),
            "--output-prefix", _tag(system),
            "--report-name", Path(paths["dump_report"]).name,
        ],
        log=f"outputs/round1/logs/crossfit_profile/jobs/{name}.log",
        outputs=[paths["dump"], paths["dump_report"]], gpu=gpu,
        system=system, seed=seed, phase="dump",
    )


def _run_job(job: Job) -> dict[str, object]:
    log_path = REPO / job.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(job.gpu)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    started_at = _utc_now()
    started = time.perf_counter()
    print(f"started {job.name} on GPU {job.gpu}", flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== attempt {started_at} ===\n")
        handle.write("COMMAND: " + " ".join(job.command) + "\n")
        handle.write(f"CUDA_VISIBLE_DEVICES={job.gpu}\n")
        handle.flush()
        completed = subprocess.run(
            job.command, cwd=REPO, env=env,
            stdout=handle, stderr=subprocess.STDOUT, check=False,
        )
    missing = [path for path in job.outputs if not (REPO / path).is_file()]
    row = {
        **asdict(job), "started_at": started_at, "completed_at": _utc_now(),
        "seconds": time.perf_counter() - started,
        "returncode": completed.returncode, "missing_outputs": missing,
        "cuda_visible_devices": str(job.gpu),
    }
    if completed.returncode or missing:
        raise RuntimeError(f"job failed: {json.dumps(row)}")
    return row


def _job_is_valid(job: Job) -> bool:
    """Reuse only complete artifacts; reject corrupt or inconsistent files."""
    if not all((REPO / path).is_file() for path in job.outputs):
        return False
    paths = _paths(job.system, job.seed)
    if job.phase == "training":
        _verify_checkpoint(job.system, job.seed, paths)
        return True
    metrics = _load_json(paths["metrics"])
    if job.phase == "evaluation":
        evaluated = _load_json(paths["evaluation"])
        return _metric_delta(evaluated, metrics["test_metrics"]) < PARITY_TOLERANCE
    dumped = _dump(paths["dump"])
    dump_report = _load_json(paths["dump_report"])
    dump_metrics = _finite_metrics(
        flow_metrics(dumped["prediction"], dumped["target"]), "resume_dump_metrics"
    )
    score = dump_metrics["station_score"]
    recorded = _reported_dump_score(dump_report, job.seed)
    reference = _required_finite_number(metrics.get("test_metrics"), "station_score", "resume_metrics.test_metrics")
    return max(abs(score - reference), abs(recorded - reference)) < PARITY_TOLERANCE


def _save_status(status: dict[str, object]) -> None:
    status["updated_at"] = _utc_now()
    _assert_finite_numbers(status, "status")
    save_json(REPO / STATUS_PATH, status)


def _run_phase(
    jobs: list[Job], *, status: dict[str, object], records: dict[str, object]
) -> list[dict[str, object]]:
    if jobs and (len(jobs) > 8 or min(job.gpu for job in jobs) < 0 or max(job.gpu for job in jobs) >= 4):
        raise ValueError("formal queue supports eight jobs on at most four GPUs")
    if not jobs:
        return []
    groups = {gpu: [job for job in jobs if job.gpu == gpu] for gpu in sorted({job.gpu for job in jobs})}
    rows: list[dict[str, object]] = []
    status_lock = threading.Lock()

    def run_gpu_queue(gpu_jobs: list[Job]) -> list[dict[str, object]]:
        """One worker owns one GPU and drains only that GPU's serial queue."""
        gpu_rows: list[dict[str, object]] = []
        for job in gpu_jobs:
            with status_lock:
                status["jobs"][job.name]["state"] = "running"
                _save_status(status)
            try:
                row = _run_job(job)
            except Exception:
                with status_lock:
                    status["jobs"][job.name]["state"] = "failed"
                    status["failed"] = int(status["failed"]) + 1
                    _save_status(status)
                raise
            gpu_rows.append(row)
            with status_lock:
                rows.append(row)
                status["jobs"][job.name].update({"state": "completed", "reused": False})
                status["completed"] = int(status["completed"]) + 1
                records["phases"].setdefault(job.phase, []).append(row)
                _save_status(status)
                save_json(REPO / COMMAND_PATH, records)
            print(f"completed {row['name']} in {row['seconds']:.1f}s", flush=True)
        return gpu_rows

    # A worker never takes another GPU's jobs, so each device has <=1 live job.
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = [pool.submit(run_gpu_queue, groups[gpu]) for gpu in groups]
        for future in as_completed(futures):
            future.result()
    return sorted(rows, key=lambda row: str(row["name"]))


def run_formal() -> None:
    # Smoke was completed and independently checked before this entry point.
    smoke = _paths("shanghai", 1, smoke=True)
    for key in ("checkpoint", "metrics", "evaluation", "dump", "dump_report"):
        if not (REPO / smoke[key]).is_file():
            raise FileNotFoundError(f"required smoke artifact missing: {smoke[key]}")
    available = torch.cuda.device_count()
    if available < 4:
        raise RuntimeError(f"four idle GPUs are required by this queue; found {available}")
    specifications = [(system, seed) for system, seeds in SEEDS.items() for seed in seeds]
    records: dict[str, object] = {
        "started_at": _utc_now(), "invocation": [sys.executable, "scripts/crossfit_profile.py", "formal"],
        "max_parallel": 4, "phases": {},
    }
    status: dict[str, object] = {
        "pid": os.getpid(), "state": "running", "total": TOTAL_PIPELINE_STEPS,
        "completed": 0, "failed": 0, "log_path": str(QUEUE_LOG_PATH),
        "status_path": str(STATUS_PATH), "started_at": _utc_now(),
        "current_phase": "resume_validation", "max_parallel": 4, "jobs": {},
    }
    _save_status(status)
    print(f"crossfit queue pid={os.getpid()} status={STATUS_PATH}", flush=True)
    try:
        for phase, factory in (
            ("training", training_job),
            ("evaluation", evaluation_job),
            ("dump", dump_job),
        ):
            status["current_phase"] = phase
            _save_status(status)
            jobs = [factory(system, seed, index % 4) for index, (system, seed) in enumerate(specifications)]
            pending: list[Job] = []
            for job in jobs:
                status["jobs"][job.name] = {"phase": phase, "state": "pending", "log": job.log}
                if _job_is_valid(job):
                    reused = {
                        **asdict(job), "reused": True, "returncode": 0,
                        "missing_outputs": [], "seconds": 0.0,
                        "completed_at": _utc_now(), "cuda_visible_devices": str(job.gpu),
                    }
                    records["phases"].setdefault(phase, []).append(reused)
                    status["jobs"][job.name].update({"state": "completed", "reused": True})
                    status["completed"] = int(status["completed"]) + 1
                    print(f"reused validated {job.name}", flush=True)
                else:
                    pending.append(job)
            _save_status(status)
            save_json(REPO / COMMAND_PATH, records)
            _run_phase(pending, status=status, records=records)
            records["phases"][phase] = sorted(records["phases"][phase], key=lambda row: str(row["name"]))
            save_json(REPO / COMMAND_PATH, records)
        # Freeze command provenance before the manifest hashes this file.
        records["completed_at"] = _utc_now()
        save_json(REPO / COMMAND_PATH, records)
        for step, function in (("paired_analysis", lambda: analyze()), ("manifest", manifest)):
            status["current_phase"] = step
            status["jobs"][step] = {"phase": step, "state": "running", "reused": False}
            _save_status(status)
            print(f"started {step}", flush=True)
            function()
            status["jobs"][step]["state"] = "completed"
            status["completed"] = int(status["completed"]) + 1
            _save_status(status)
        status["state"] = "completed"
        status["current_phase"] = "completed"
        _save_status(status)
        print(f"saved actual commands to {COMMAND_PATH}", flush=True)
    except Exception as error:
        status["state"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        _save_status(status)
        raise


def _assert_finite_numbers(payload: object, path: str = "$") -> None:
    """Reject every NaN/Inf in JSON-like numeric trees before any reduction."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_finite_numbers(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _assert_finite_numbers(value, f"{path}[{index}]")
    elif isinstance(payload, (int, float, np.integer, np.floating)) and not isinstance(payload, (bool, np.bool_)):
        if not math.isfinite(float(payload)):
            raise ValueError(f"non-finite numeric value at {path}")


def _required_finite_number(mapping: object, key: str, path: str) -> float:
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"missing numeric field {path}.{key}")
    value = mapping[key]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"numeric field {path}.{key} is bool or non-numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite numeric field {path}.{key}")
    return result


def _finite_metrics(value: object, path: str) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{path} must be a non-empty flat metric mapping")
    return {
        str(key): _required_finite_number(value, str(key), path)
        for key in value
    }


def _load_json(path: str | Path) -> dict:
    with (REPO / path).open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    _assert_finite_numbers(value, str(path))
    return value


def _dump(path: str) -> dict[str, np.ndarray]:
    with np.load(REPO / path, allow_pickle=False) as payload:
        result = {name: np.asarray(payload[name]) for name in payload.files}
    required = {"prediction", "target", "origins"}
    if not required <= set(result):
        raise ValueError(f"dump {path} lacks {sorted(required - set(result))}")
    if result["prediction"].shape != result["target"].shape:
        raise ValueError(f"prediction/target shape mismatch in {path}")
    for name, values in result.items():
        if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
            raise ValueError(f"non-finite array {name} in {path}")
    return result


def _metric_delta(left: dict[str, float], right: dict[str, float]) -> float:
    # Validate every field first: max() can hide a later NaN after a zero delta.
    checked_left = _finite_metrics(left, "left_metrics")
    checked_right = _finite_metrics(right, "right_metrics")
    if set(checked_left) != set(checked_right):
        raise ValueError("evaluate/test metric keys differ")
    return float(max(abs(checked_left[key] - checked_right[key]) for key in checked_left))


def _reported_dump_score(report: object, seed: int) -> float:
    if not isinstance(report, dict) or not isinstance(report.get("timing"), dict):
        raise ValueError("dump report is missing timing")
    timing = report["timing"]
    row = timing.get(str(seed))
    return _required_finite_number(row, "station_score", f"dump_report.timing.{seed}")


def _window_error_series(dump: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    error = np.abs(
        np.asarray(dump["prediction"], dtype=np.float64)
        - np.asarray(dump["target"], dtype=np.float64)
    )
    return {
        "overall": error.mean(axis=(1, 2, 3)),
        "entry": error[..., 0].mean(axis=(1, 2)),
        "exit": error[..., 1].mean(axis=(1, 2)),
        **{
            f"horizon_{horizon + 1}": error[:, horizon].mean(axis=(1, 2))
            for horizon in range(error.shape[1])
        },
    }


def _paired_summary(
    differences: list[np.ndarray], *, replicates: int, rng: np.random.Generator,
) -> dict[str, object]:
    if not differences or any(not len(values) or not np.isfinite(values).all() for values in differences):
        raise ValueError("paired differences must be non-empty and finite")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    per_seed = [float(values.mean()) for values in differences]
    estimates = _hierarchical_bootstrap(differences, replicates=replicates, rng=rng)
    if not np.isfinite(estimates).all():
        raise ValueError("non-finite paired bootstrap estimate")
    mean = float(np.mean(per_seed))
    return {
        "per_seed": per_seed,
        "mean": mean,
        "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
        "ci95": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))],
        "block_length": max(1, int(np.ceil(min(map(len, differences)) ** (1.0 / 3.0)))),
        "direction": "crossfit_better" if mean > 0 else "crossfit_worse" if mean < 0 else "no_difference",
    }


def _score_summary(values: list[float]) -> dict[str, float]:
    if not values or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in values):
        raise ValueError("score summary inputs must be finite numbers")
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _verify_checkpoint(system: str, seed: int, paths: dict[str, str]) -> tuple[dict, dict]:
    checkpoint = torch.load(REPO / paths["checkpoint"], map_location="cpu")
    validate_checkpoint_internal_consistency(checkpoint)
    metrics = _load_json(paths["metrics"])
    config = load_config(REPO / paths["config"])
    validate_head_artifacts(
        REPO / paths["checkpoint"], REPO / paths["metrics"], seed=seed,
        variant=ARM, residual_bound=7.5, hidden_dim=128, learning_rate=0.001,
        validation_only=False, backbone_checkpoint_path=REPO / paths["backbone"],
    )
    full = checkpoint_evaluation_reliability(checkpoint)
    fold_profiles = {
        fold: {key: value.numpy().astype(np.float32) for key, value in values.items()}
        for fold, values in checkpoint["fold_reliability"].items()
    }
    metadata = checkpoint["profile_metadata"]
    folds = make_crossfit_folds(
        int(metadata["full_train_profile"]["origin_count"]),
        history_steps=int(config["model"]["history_steps"]),
        horizon_steps=int(config["model"]["horizon_steps"]),
    )
    expected = profile_metadata(
        folds=folds, history_steps=int(config["model"]["history_steps"]),
        horizon_steps=int(config["model"]["horizon_steps"]),
        full_reliability=full, fold_reliability=fold_profiles,
    )
    if metadata != expected:
        raise ValueError(f"fold/profile provenance mismatch for {system} seed {seed}")
    return checkpoint, metrics


def analyze(replicates: int = 10000, output: Path | None = REPORT_PATH) -> dict[str, object]:
    rng = np.random.default_rng(RNG_SEED)
    report: dict[str, object] = {
        "protocol": {
            "profile_protocol": PROFILE_PROTOCOL,
            "variant": ARM,
            "backbone_frozen": True,
            "backbone_crossfitted": False,
            "fold_count": 2,
            "fold_split": "consecutive_half_training_forecast_origins",
            "boundary_purge_origins": 14,
            "training_context": "complementary_purged_fold_profile",
            "validation_test_context": "checkpoint_full_train_reliability",
            "context_channels": "5:9 absolute_mean/signed_mean, existing estimator",
            "residual_bound": 7.5,
            "paired_reference": "same-seed in-sample AGCRN base and identical test origins",
            "difference_sign": "in_sample minus crossfit; positive favors crossfit",
            "folds_are_not_training_seeds": True,
            "limitation": "Backbone was already trained with the original full-training protocol; only profile/head coupling is cross-fitted.",
            "paper_main_construction_changed": False,
        },
        "coverage": {f"{system}_seeds": seeds for system, seeds in SEEDS.items()},
        "systems": {},
    }
    all_checks: list[bool] = []
    for system, seeds in SEEDS.items():
        differences: dict[str, list[np.ndarray]] = {}
        run_rows: dict[str, object] = {}
        base_scores: list[float] = []
        crossfit_scores: list[float] = []
        for seed in seeds:
            paths = _paths(system, seed)
            checkpoint, metrics = _verify_checkpoint(system, seed, paths)
            checkpoint_sha256 = file_sha256(REPO / paths["checkpoint"])
            evaluated = _load_json(paths["evaluation"])
            dump_report = _load_json(paths["dump_report"])
            crossfit_dump = _dump(paths["dump"])
            base_dump = _dump(paths["base_dump"])
            if not np.array_equal(crossfit_dump["origins"], base_dump["origins"]):
                raise ValueError(f"test origins differ for {system} seed {seed}")
            if not np.array_equal(crossfit_dump["target"], base_dump["target"]):
                raise ValueError(f"test targets differ for {system} seed {seed}")
            crossfit_errors = _window_error_series(crossfit_dump)
            base_errors = _window_error_series(base_dump)
            for name in crossfit_errors:
                differences.setdefault(name, []).append(base_errors[name] - crossfit_errors[name])
            evaluation_delta = _metric_delta(evaluated, metrics["test_metrics"])
            dump_metrics = _finite_metrics(
                flow_metrics(crossfit_dump["prediction"], crossfit_dump["target"]),
                f"{system}.seed{seed}.dump_metrics",
            )
            dump_score = dump_metrics["station_score"]
            reference_score = _required_finite_number(
                metrics.get("test_metrics"), "station_score", f"{system}.seed{seed}.test_metrics"
            )
            dump_delta = abs(dump_score - reference_score)
            reported_dump_score = _reported_dump_score(dump_report, seed)
            report_dump_delta = abs(reported_dump_score - dump_score)
            passed = evaluation_delta < PARITY_TOLERANCE and dump_delta < PARITY_TOLERANCE and report_dump_delta < PARITY_TOLERANCE
            all_checks.append(passed)
            base_score = float(base_errors["overall"].mean())
            crossfit_score = float(crossfit_errors["overall"].mean())
            base_scores.append(base_score)
            crossfit_scores.append(crossfit_score)
            run_rows[str(seed)] = {
                "checkpoint": paths["checkpoint"], "checkpoint_sha256": checkpoint_sha256,
                "metrics": paths["metrics"], "evaluation": paths["evaluation"], "dump": paths["dump"],
                "in_sample_base_dump": paths["base_dump"],
                "profile_protocol": checkpoint["profile_protocol"],
                "fold_profile_sha256": {
                    fold: row["profile_sha256"]
                    for fold, row in checkpoint["profile_metadata"]["folds"].items()
                },
                "full_train_profile_sha256": checkpoint["profile_metadata"]["full_train_profile"]["profile_sha256"],
                "test_metrics": metrics["test_metrics"],
                "independent_evaluate_max_abs_delta": evaluation_delta,
                "dump_station_score": dump_score,
                "dump_metric_abs_delta": dump_delta,
                "dump_report_abs_delta": report_dump_delta,
                "origins_match": True, "targets_match": True,
                "shape": list(crossfit_dump["prediction"].shape),
                "finite": True, "full_train_eval_profile_restored": True,
                "frozen_backbone_identity_verified": True,
                "in_sample_station_score": base_score,
                "crossfit_station_score": crossfit_score,
                "passed": passed,
            }
            print(f"parity {system} seed {seed}: evaluate={evaluation_delta:.3g}, dump={dump_delta:.3g}", flush=True)
            del checkpoint, crossfit_dump, base_dump
        paired = {
            name: _paired_summary(values, replicates=replicates, rng=rng)
            for name, values in differences.items()
        }
        report["systems"][system] = {
            "seeds": seeds, "runs": run_rows,
            "score_summary": {
                "in_sample": _score_summary(base_scores),
                "crossfit_profile": _score_summary(crossfit_scores),
            },
            "paired_in_sample_minus_crossfit": paired,
            "overall_direction": paired["overall"]["direction"],
        }
    smoke_paths = _paths("shanghai", 1, smoke=True)
    smoke_checkpoint, smoke_metrics = _verify_checkpoint("shanghai", 1, smoke_paths)
    smoke_checkpoint_sha256 = file_sha256(REPO / smoke_paths["checkpoint"])
    smoke_eval = _load_json(smoke_paths["evaluation"])
    smoke_dump = _dump(smoke_paths["dump"])
    smoke_dump_report = _load_json(smoke_paths["dump_report"])
    smoke_eval_delta = _metric_delta(smoke_eval, smoke_metrics["test_metrics"])
    smoke_dump_metrics = _finite_metrics(
        flow_metrics(smoke_dump["prediction"], smoke_dump["target"]), "smoke.dump_metrics"
    )
    smoke_dump_score = smoke_dump_metrics["station_score"]
    smoke_reference = _required_finite_number(
        smoke_metrics.get("test_metrics"), "station_score", "smoke.test_metrics"
    )
    smoke_dump_delta = abs(smoke_dump_score - smoke_reference)
    smoke_reported_score = _reported_dump_score(smoke_dump_report, 1)
    smoke_report_delta = abs(smoke_reported_score - smoke_dump_score)
    smoke_passed = max(smoke_eval_delta, smoke_dump_delta, smoke_report_delta) < PARITY_TOLERANCE
    all_checks.append(smoke_passed)
    report["verification"] = {
        "all_passed": bool(all(all_checks)),
        "formal_runs_passed": int(sum(all_checks[:8])),
        "formal_run_count": 8,
        "evaluate_parity_tolerance": PARITY_TOLERANCE,
        "dump_parity_tolerance": PARITY_TOLERANCE,
        "smoke_shanghai_seed1_passed": smoke_passed,
        "smoke_checkpoint_sha256": smoke_checkpoint_sha256,
        "smoke_evaluate_max_abs_delta": smoke_eval_delta,
        "smoke_dump_metric_abs_delta": smoke_dump_delta,
        "smoke_dump_report_abs_delta": smoke_report_delta,
        "checkpoint_restore_and_frozen_backbone_verified": True,
        "all_predictions_finite": True,
        "paired_origins_and_targets_verified": True,
    }
    if not isinstance(report["verification"]["all_passed"], bool) or not report["verification"]["all_passed"]:
        raise ValueError("crossfit verification failed; report not written")
    _assert_finite_numbers(report, "final_analysis")
    if output is not None:
        save_json(REPO / output, report)
        print(f"saved paired analysis to {output}")
    return report


def _smoke_commands() -> list[dict[str, object]]:
    paths = _paths("shanghai", 1, smoke=True)
    return [
        {
            "phase": "smoke_train", "cuda_visible_devices": "0",
            "command": [sys.executable, "train.py", "--config", paths["config"], "--seed", "1", "--variant", ARM, "--backbone-checkpoint", paths["backbone"], "--checkpoint", paths["checkpoint"], "--metrics", paths["metrics"], "--od-cache", "outputs/round1/cache/od_prior_metroflow.npz"],
            "log": "outputs/round1/logs/crossfit_profile/smoke/train_shanghai_seed1.log",
        },
        {
            "phase": "smoke_evaluate", "cuda_visible_devices": "0",
            "command": [sys.executable, "scripts/evaluate.py", "--config", paths["config"], "--checkpoint", paths["checkpoint"], "--output", paths["evaluation"]],
            "log": "outputs/round1/logs/crossfit_profile/smoke/evaluate_shanghai_seed1.log",
        },
        {
            "phase": "smoke_dump", "cuda_visible_devices": "0",
            "command": [sys.executable, "scripts/dump_test_predictions.py", "--config", paths["config"], "--seeds", "1", "--checkpoint-pattern", paths["checkpoint"], "--output-dir", str(Path(paths["dump"]).parent), "--output-prefix", _tag("shanghai"), "--report-name", Path(paths["dump_report"]).name],
            "log": "outputs/round1/logs/crossfit_profile/smoke/dump_shanghai_seed1.log",
        },
    ]


def _write_code_diff() -> dict[str, str]:
    tracked = subprocess.check_output(["git", "diff", "--", "code/MARS-Flow"], cwd=WORKTREE)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "code/MARS-Flow"],
        cwd=WORKTREE, text=True,
    ).splitlines()
    sections = [tracked]
    for relative in sorted(path for path in untracked if path.endswith(".py")):
        content = (WORKTREE / relative).read_bytes()
        sections.append(f"\n--- untracked: {relative}\n".encode() + content)
    payload = b"".join(sections)
    destination = REPO / DIFF_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return {
        "path": str(DIFF_PATH), "sha256": hashlib.sha256(payload).hexdigest(),
        "code_diff_sha256": code_diff_sha256(REPO),
    }


def _hash_paths(paths: list[str]) -> dict[str, str]:
    return {path: file_sha256(REPO / path) for path in sorted(set(paths))}


def _manifest_inference_parity(
    system: str,
    seed: int,
    paths: dict[str, str],
    *,
    smoke: bool,
    expected_checkpoint_sha256: object,
    commands: list[dict[str, object]],
) -> dict[str, object]:
    """Replay current checkpoint and bind it to analysis/evaluation/dump."""
    checkpoint_path = REPO / paths["checkpoint"]
    if not isinstance(expected_checkpoint_sha256, str) or len(expected_checkpoint_sha256) != 64:
        raise ValueError("analysis is missing checkpoint SHA256; regenerate analysis")
    before = file_sha256(checkpoint_path)
    if before != expected_checkpoint_sha256:
        raise ValueError(f"checkpoint SHA256 differs from analysis for {system} seed {seed}")
    suffix = ".smoke" if smoke else ""
    relative_output = Path(
        "outputs/round1/logs/crossfit_profile/manifest_parity"
        f"/{_tag(system)}_seed{seed}{suffix}.evaluate.json"
    )
    relative_log = relative_output.with_suffix(".log")
    (REPO / relative_log).parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(Path(__file__).resolve().parent / "evaluate.py"),
        "--config", str(REPO / paths["config"]),
        "--checkpoint", str(checkpoint_path),
        "--output", str(REPO / relative_output),
    ]
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    with (REPO / relative_log).open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command, cwd=REPO, env=env, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    commands.append({
        "phase": "manifest_real_inference_parity", "command": command,
        "checkpoint_sha256": before, "returncode": completed.returncode,
        "log": str(relative_log), "output": str(relative_output),
    })
    if completed.returncode or not (REPO / relative_output).is_file():
        raise ValueError(f"manifest real inference failed for {system} seed {seed}: {relative_log}")
    # Revalidate after inference and reject any concurrent checkpoint replacement.
    checkpoint, metrics = _verify_checkpoint(system, seed, paths)
    after = file_sha256(checkpoint_path)
    if after != before:
        raise ValueError(f"checkpoint changed during manifest inference for {system} seed {seed}")
    replayed = _load_json(relative_output)
    evaluated = _load_json(paths["evaluation"])
    dumped = _dump(paths["dump"])
    dump_report = _load_json(paths["dump_report"])
    evaluation_delta = _metric_delta(replayed, evaluated)
    training_delta = _metric_delta(replayed, metrics["test_metrics"])
    dump_metrics = _finite_metrics(
        flow_metrics(dumped["prediction"], dumped["target"]), "manifest.dump_metrics"
    )
    replayed_core = {key: replayed[key] for key in dump_metrics}
    dump_delta = _metric_delta(dump_metrics, replayed_core)
    report_delta = abs(_reported_dump_score(dump_report, seed) - replayed["station_score"])
    deltas = {
        "evaluation_max_abs_delta": evaluation_delta,
        "training_test_max_abs_delta": training_delta,
        "dump_core_max_abs_delta": dump_delta,
        "dump_report_station_score_abs_delta": report_delta,
    }
    if not all(value < PARITY_TOLERANCE for value in deltas.values()):
        raise ValueError(f"manifest real-inference parity failed for {system} seed {seed}: {deltas}")
    return {
        "checkpoint_sha256": before,
        "replay_evaluation": str(relative_output),
        "replay_log": str(relative_log),
        **deltas,
        "passed": True,
    }


def manifest() -> None:
    report = _load_json(REPORT_PATH)
    if not isinstance(report.get("verification"), dict) or not isinstance(report["verification"].get("all_passed"), bool):
        raise ValueError("crossfit report verification.all_passed must be boolean")
    if not isinstance(report.get("protocol"), dict) or report["protocol"].get("profile_protocol") != PROFILE_PROTOCOL or not report["verification"]["all_passed"]:
        raise ValueError("verified crossfit report is required before manifest")
    # Independent manifest gate: rebuild every verification from current files.
    # This rejects post-analysis checkpoint/metric/dump/report mutations instead
    # of trusting a historical all_passed flag or merely reading metadata.
    fresh_report = analyze(output=None)
    if fresh_report != report:
        raise ValueError("stored analysis does not exactly match current artifact revalidation")
    commands = _smoke_commands()
    command_record = _load_json(COMMAND_PATH)
    for phase, rows in command_record["phases"].items():
        commands.extend({"phase": phase, **row} for row in rows)
    commands.append({
        "phase": "paired_analysis_and_manifest",
        "command": command_record.get("invocation", [sys.executable, "scripts/crossfit_profile.py", "formal"]),
        "execution": "in-process finalization by the detached formal queue",
    })
    inputs: list[str] = []
    outputs: list[str] = [str(REPORT_PATH)]
    run_rows: list[dict[str, object]] = []
    for system, seeds in SEEDS.items():
        config = load_config(REPO / _config(system))
        inputs += [_config(system), str(config["data"]["prepared_path"])]
        for seed in seeds:
            paths = _paths(system, seed)
            inputs += [paths["backbone"], paths["base_checkpoint"], paths["base_dump"]]
            outputs += [paths[key] for key in ("checkpoint", "metrics", "evaluation", "dump", "dump_report")]
            checkpoint, current_metrics = _verify_checkpoint(system, seed, paths)
            if current_metrics != _load_json(paths["metrics"]):
                raise ValueError(f"metrics changed during manifest validation: {system} seed {seed}")
            expected_sha = fresh_report["systems"][system]["runs"][str(seed)].get("checkpoint_sha256")
            parity = _manifest_inference_parity(
                system, seed, paths, smoke=False,
                expected_checkpoint_sha256=expected_sha, commands=commands,
            )
            outputs.append(str(parity["replay_evaluation"]))
            run_rows.append({
                "system": system, "seed": seed,
                "backbone_input": paths["backbone"],
                "checkpoint": paths["checkpoint"],
                "checkpoint_sha256": parity["checkpoint_sha256"],
                "profile_metadata": checkpoint["profile_metadata"],
                "manifest_real_inference_parity": parity,
            })
            del checkpoint
    smoke_paths = _paths("shanghai", 1, smoke=True)
    smoke_checkpoint, smoke_metrics = _verify_checkpoint("shanghai", 1, smoke_paths)
    if smoke_metrics != _load_json(smoke_paths["metrics"]):
        raise ValueError("smoke metrics changed during manifest validation")
    smoke_parity = _manifest_inference_parity(
        "shanghai", 1, smoke_paths, smoke=True,
        expected_checkpoint_sha256=fresh_report["verification"].get("smoke_checkpoint_sha256"),
        commands=commands,
    )
    outputs += [smoke_paths[key] for key in ("checkpoint", "metrics", "evaluation", "dump", "dump_report")]
    outputs.append(str(smoke_parity["replay_evaluation"]))
    diff = _write_code_diff()
    outputs += [str(COMMAND_PATH), diff["path"]]
    status_after = subprocess.check_output(["git", "status", "--short"], cwd=WORKTREE, text=True)
    status_path = Path("outputs/round1/logs/crossfit_profile/git_status_after.txt")
    (REPO / status_path).write_text(status_after, encoding="utf-8")
    no_staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=WORKTREE).returncode == 0
    payload = {
        "schema_version": 1, "arm": ARM, "created_at": _utc_now(),
        "protocol": fresh_report["protocol"], "coverage": fresh_report["coverage"],
        "verification": {
            **fresh_report["verification"],
            "manifest_independent_checkpoint_revalidation": True,
            "manifest_current_analysis_exact_match": True,
            "manifest_historical_all_passed_only": False,
            "manifest_real_inference_parity_passed": True,
            "manifest_real_inference_checkpoint_count": 9,
        },
        "smoke_manifest_real_inference_parity": smoke_parity,
        "actual_commands": commands,
        "command_record": str(COMMAND_PATH),
        "inputs_sha256": _hash_paths(inputs),
        "outputs_sha256": _hash_paths(outputs),
        "runs": run_rows,
        "folds_and_profiles": "runs[].profile_metadata includes fit/source origin hashes, full/fold profile hashes, purge and deployment sources",
        "environment": {
            "python": sys.version.split()[0], "platform": platform.system(),
            "torch": torch.__version__, "numpy": np.__version__,
            "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
            "gpu_count_at_manifest": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
            "max_parallel": 4,
        },
        "code_diff": diff,
        "git_status_before": "outputs/round1/logs/crossfit_profile_git_status_before.txt",
        "git_status_after": str(status_path),
        "no_staged_files": no_staged,
        "historical_inputs_read_only": True,
        "manuscript_modified": False,
        "commits_or_pushes_created": False,
    }
    _assert_finite_numbers(payload, "manifest")
    save_json(REPO / MANIFEST_PATH, payload)
    print(f"saved manifest to {MANIFEST_PATH}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("formal", help="run eight formal jobs after completed smoke")
    analysis = subparsers.add_parser("analyze", help="paired analysis and parity gate")
    analysis.add_argument("--replicates", type=int, default=10000)
    analysis.add_argument("--output", type=Path, default=REPORT_PATH)
    subparsers.add_parser("manifest", help="write SHA/commands/environment manifest")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.action == "formal":
        run_formal()
    elif args.action == "analyze":
        analyze(replicates=args.replicates, output=args.output)
    else:
        manifest()


if __name__ == "__main__":
    main()
