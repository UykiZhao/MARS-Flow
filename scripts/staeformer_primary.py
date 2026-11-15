"""Independent R2-2 within-day STAEformer five-seed comparison queue.

Historical seeds 1--3 are read-only inputs and are reused only after adapter,
checkpoint, prediction, metric-parity, and content-provenance validation. All
new checkpoints, metrics, predictions, logs, and analyses live in round1.
"""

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
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.data import chronological_splits, load_prepared_data
from mars_flow.metrics import flow_metrics
from mars_flow.staeformer_backbone import (
    STAEformerBackbone,
    STAEformerBackboneConfig,
    build_staeformer,
)
from mars_flow.utils import load_config, save_json
from scripts.paired_analysis import _hierarchical_bootstrap
from scripts.round1_provenance import (
    actual_od_cache_input,
    code_diff_sha256,
    file_sha256,
    provenance_path,
    validate_provenance,
    write_provenance,
)
from scripts.train_mars_flow import validate_head_artifacts

REPO = Path(__file__).resolve().parents[1]
WORKTREE = REPO.parents[1]
SYSTEMS = ("shanghai", "hangzhou")
SEEDS = {system: [1, 2, 3, 4, 5] for system in SYSTEMS}
AGCRN_PAIR_SEEDS = {system: list(SEEDS[system]) for system in SYSTEMS}
HISTORICAL_SEEDS = (1, 2, 3)
EXPECTED_STEPS_PER_DAY = {"shanghai": 102, "hangzhou": 144}
RNG_SEED = 20260916
PARITY_TOLERANCE = 1e-3
GPU_MEMORY_LIMIT_MIB = 512
ARM = "staeformer_primary"
ROUND1 = Path("outputs/round1")
LOG_ROOT = ROUND1 / "logs/staeformer_primary"
STATUS_PATH = LOG_ROOT / "status.json"
QUEUE_LOG_PATH = LOG_ROOT / "queue.log"
INVENTORY_PATH = ROUND1 / "json/staeformer_primary_inventory.json"
REPORT_PATH = ROUND1 / "json/staeformer_primary_5seed.json"
MANIFEST_PATH = ROUND1 / "json/staeformer_primary_run_manifest.json"
SMOKE_ROOT = ROUND1 / "smoke/staeformer_primary"
SMOKE_REPORT_PATH = SMOKE_ROOT / "smoke.json"
SMOKE_STATUS_PATH = LOG_ROOT / "smoke/status.json"
SMOKE_QUEUE_LOG_PATH = LOG_ROOT / "smoke/queue.log"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: str | Path) -> dict:
    with (REPO / path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    _assert_finite_numbers(payload, str(path))
    return payload


def _assert_finite_numbers(payload: object, path: str = "$") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_finite_numbers(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _assert_finite_numbers(value, f"{path}[{index}]")
    elif isinstance(payload, (int, float, np.integer, np.floating)) and not isinstance(
        payload, (bool, np.bool_)
    ):
        if not math.isfinite(float(payload)):
            raise ValueError(f"non-finite numeric value at {path}")


def _assert_finite_tensors(payload: object, path: str = "checkpoint") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_finite_tensors(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _assert_finite_tensors(value, f"{path}[{index}]")
    elif isinstance(payload, torch.Tensor):
        if not (payload.dtype.is_floating_point or payload.dtype.is_complex):
            return
        if not bool(torch.isfinite(payload).all()):
            raise ValueError(f"NaN/Inf tensor at {path}")
    elif isinstance(payload, np.ndarray):
        if np.issubdtype(payload.dtype, np.floating) and not np.isfinite(payload).all():
            raise ValueError(f"NaN/Inf array at {path}")


def _assert_round1_path(relative: str) -> None:
    path = Path(relative)
    if (
        path.is_absolute()
        or path.parts[:2] != ("outputs", "round1")
        or ".." in path.parts
    ):
        raise ValueError(f"new output must be below outputs/round1: {relative}")


def _config(system: str) -> str:
    if system not in SYSTEMS:
        raise ValueError(f"unknown system: {system}")
    # Never select the panel-global compatibility arm for this comparison.
    return f"configs/staeformer_{system}.yaml"


def validate_adapter_identity(
    config: dict[str, object], system: str, *, observed_steps: int | None = None
) -> dict[str, object]:
    """Normalize the legacy omitted field and require repaired within-day TOD."""
    if system not in EXPECTED_STEPS_PER_DAY:
        raise ValueError(f"unknown system: {system}")
    normalized = dict(config)
    normalized.setdefault("time_encoding", "within_day")
    expected_steps = EXPECTED_STEPS_PER_DAY[system]
    if observed_steps is not None and int(observed_steps) != expected_steps:
        raise ValueError(
            f"{system} data has {observed_steps} slots/day, expected {expected_steps}"
        )
    if normalized.get("time_encoding") != "within_day":
        raise ValueError("R2-2 requires within_day, not panel_global")
    if int(normalized.get("steps_per_day", -1)) != expected_steps:
        raise ValueError(f"{system} steps_per_day must be {expected_steps}")
    return normalized


def run_paths(
    system: str, seed: int, *, source: str = "round1"
) -> dict[str, str]:
    if seed not in SEEDS[system]:
        raise ValueError(f"seed must be in 1..5: {seed}")
    if source not in {"historical", "round1", "smoke"}:
        raise ValueError(f"unknown artifact source: {source}")
    tag = f"staeformer_{system}_seed{seed}"
    if source == "historical":
        if seed not in HISTORICAL_SEEDS:
            raise ValueError("only seeds 1--3 have historical within-day arms")
        return {
            "backbone": f"checkpoints/{tag}.pt",
            "backbone_metrics": f"outputs/{tag}.metrics.json",
            "checkpoint": f"checkpoints/mars_flow_{tag}.pt",
            "metrics": f"outputs/metrics_{tag}.json",
            "dump": f"outputs/preds/{tag}.npz",
            "dump_report": f"outputs/preds/dump_report_staeformer_{system}.json",
            "config": _config(system),
        }
    if source == "smoke":
        root = SMOKE_ROOT / f"{system}_seed{seed}"
        backbone = root / f"{tag}.pt"
        checkpoint = root / f"mars_flow_{tag}.pt"
        return {
            "backbone": str(backbone),
            "backbone_metrics": str(backbone.with_suffix(".metrics.json")),
            "checkpoint": str(checkpoint),
            "metrics": str(checkpoint.with_suffix(".metrics.json")),
            "dump": str(root / f"{tag}.npz"),
            "dump_report": str(root / f"{tag}_dump_report.json"),
            "config": _config(system),
        }
    root = ROUND1
    return {
        "backbone": str(root / "checkpoints/staeformer_primary" / f"{tag}.pt"),
        "backbone_metrics": str(root / "metrics/staeformer_primary" / f"{tag}.metrics.json"),
        "checkpoint": str(root / "checkpoints/staeformer_primary" / f"mars_flow_{tag}.pt"),
        "metrics": str(root / "metrics/staeformer_primary" / f"mars_flow_{tag}.json"),
        "dump": str(root / "preds/staeformer_primary" / f"{tag}.npz"),
        "dump_report": str(root / "preds/staeformer_primary" / f"{tag}_dump_report.json"),
        "config": _config(system),
    }


@dataclass(frozen=True)
class Job:
    name: str
    stage: str
    system: str
    seed: int
    source: str
    gpu: int
    command: list[str]
    log: str
    inputs: list[str]
    outputs: list[str]

    def __post_init__(self) -> None:
        _assert_round1_path(self.log)
        if self.source != "historical":
            for output in self.outputs:
                _assert_round1_path(output)
        if not 0 <= self.gpu < 4:
            raise ValueError("GPU affinity must be in 0..3")


def _prepared_path(config_path: str) -> str:
    return str(load_config(REPO / config_path)["data"]["prepared_path"])


def _head_inputs(paths: dict[str, str]) -> list[str]:
    config_path = paths["config"]
    inputs = [config_path, _prepared_path(config_path), paths["backbone"]]
    config = load_config(REPO / config_path)
    if (REPO / config["data"]["od_path"]).exists():
        system = "shanghai" if "shanghai" in config_path else "hangzhou"
        cache = REPO / ROUND1 / "cache" / (
            f"od_prior_{'metroflow' if system == 'shanghai' else 'hz_metroflow'}.npz"
        )
        inputs.append(actual_od_cache_input(REPO, config_path, cache))
    return inputs


def make_job(system: str, seed: int, stage: str, *, source: str, gpu: int) -> Job:
    if stage not in {"backbone", "head", "dump"}:
        raise ValueError(f"unknown stage: {stage}")
    paths = run_paths(system, seed, source=source)
    name = f"{stage}_{source}_staeformer_{system}_seed{seed}"
    log = str(LOG_ROOT / ("smoke/jobs" if source == "smoke" else "jobs") / f"{name}.log")
    if stage == "backbone":
        command = [
            sys.executable,
            "scripts/train_staeformer_backbone.py",
            "--config", paths["config"],
            "--seed", str(seed),
            "--checkpoint", paths["backbone"],
            "--metrics", paths["backbone_metrics"],
        ]
        if source == "smoke":
            command += ["--epochs", "1"]
        inputs = [paths["config"], _prepared_path(paths["config"])]
        outputs = [paths["backbone"], paths["backbone_metrics"]]
    elif stage == "head":
        system_cache = "metroflow" if system == "shanghai" else "hz_metroflow"
        command = [
            sys.executable,
            "train.py",
            "--config", paths["config"],
            "--seed", str(seed),
            "--variant", "base",
            "--backbone-checkpoint", paths["backbone"],
            "--checkpoint", paths["checkpoint"],
            "--metrics", paths["metrics"],
            "--od-cache", str(ROUND1 / "cache" / f"od_prior_{system_cache}.npz"),
        ]
        inputs = _head_inputs(paths)
        outputs = [paths["checkpoint"], paths["metrics"]]
    else:
        command = [
            sys.executable,
            "scripts/dump_test_predictions.py",
            "--config", paths["config"],
            "--seeds", str(seed),
            "--checkpoint-pattern", paths["checkpoint"],
            "--output-dir", str(Path(paths["dump"]).parent),
            "--output-prefix", f"staeformer_{system}",
            "--report-name", Path(paths["dump_report"]).name,
        ]
        inputs = [
            paths["config"], _prepared_path(paths["config"]),
            paths["backbone"], paths["checkpoint"], paths["metrics"],
        ]
        outputs = [paths["dump"], paths["dump_report"]]
    return Job(
        name=name, stage=stage, system=system, seed=seed, source=source,
        gpu=gpu, command=command, log=log, inputs=inputs, outputs=outputs,
    )


def _expected_test_origins(system: str) -> np.ndarray:
    config_path = _config(system)
    config = load_config(REPO / config_path)
    data = load_prepared_data(REPO / config["data"]["prepared_path"])
    history = int(config["model"]["history_steps"])
    horizon = int(config["model"]["horizon_steps"])
    count = len(data.values) - history - horizon + 1
    _, _, test = chronological_splits(
        count,
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=horizon,
    )
    return np.arange(test.start, test.stop, dtype=np.int64)


def _validate_backbone(job: Job) -> dict[str, object]:
    paths = run_paths(job.system, job.seed, source=job.source)
    checkpoint = torch.load(REPO / paths["backbone"], map_location="cpu")
    metrics = _load_json(paths["backbone_metrics"])
    if checkpoint.get("type") != "staeformer":
        raise ValueError("not a STAEformer checkpoint")
    if not isinstance(checkpoint.get("config"), dict) or not isinstance(
        checkpoint.get("model_state"), dict
    ):
        raise ValueError("incomplete STAEformer checkpoint")
    _assert_finite_tensors(checkpoint)
    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, dict) or int(metadata.get("seed", -1)) != job.seed:
        raise ValueError("backbone seed metadata mismatch")
    if metadata != metrics:
        raise ValueError("backbone checkpoint metadata and metrics differ")
    config_path = paths["config"]
    config = load_config(REPO / config_path)
    data = load_prepared_data(REPO / config["data"]["prepared_path"])
    observed_steps = int(np.unique(data.time_keys[:, 0], return_counts=True)[1].max())
    normalized = validate_adapter_identity(
        checkpoint["config"], job.system, observed_steps=observed_steps
    )
    expected = STAEformerBackboneConfig(
        num_stations=data.values.shape[1],
        history_steps=int(config["model"]["history_steps"]),
        horizon_steps=int(config["model"]["horizon_steps"]),
        input_dim=data.values.shape[-1],
        steps_per_day=observed_steps,
        num_layers=int(config["backbone"].get("layers", 3)),
        num_heads=int(config["backbone"].get("heads", 4)),
        feed_forward_dim=int(config["backbone"].get("feed_forward_dim", 256)),
        adaptive_embedding_dim=int(config["backbone"].get("adaptive_embedding_dim", 80)),
        dropout=float(config["backbone"].get("dropout", 0.1)),
        time_encoding="within_day",
    )
    for key, value in asdict(expected).items():
        if normalized.get(key) != value:
            raise ValueError(f"STAEformer config mismatch at {key}")
    slots = np.concatenate([
        np.arange(count, dtype=np.float32)
        for count in np.unique(data.time_keys[:, 0], return_counts=True)[1]
    ])
    expected_tod = torch.from_numpy(slots / float(observed_steps))
    expected_dow = torch.from_numpy(np.asarray([
        STAEformerBackbone._weekday(int(value)) for value in data.time_keys[:, 0]
    ], dtype=np.float32))
    if not torch.equal(checkpoint["model_state"]["tod"], expected_tod):
        raise ValueError("stored TOD buffer is not repaired within-day encoding")
    if not torch.equal(checkpoint["model_state"]["dow"], expected_dow):
        raise ValueError("stored DOW buffer does not match current data")
    build_staeformer(checkpoint["config"], checkpoint["model_state"], torch.device("cpu"))
    max_epochs = 1 if job.source == "smoke" else int(config["backbone"]["epochs"])
    epochs_ran = int(metrics.get("epochs_ran", 0))
    if not 1 <= epochs_ran <= max_epochs or len(metrics.get("history", [])) != epochs_ran:
        raise ValueError("backbone epoch history is incomplete or exceeds protocol")
    if job.source != "historical":
        if metrics.get("adapter") != {
            "name": "staeformer", "time_encoding": "within_day",
            "steps_per_day": observed_steps,
        }:
            raise ValueError("new backbone lacks repaired adapter identity")
        if int(metrics.get("training_config", {}).get("max_epochs", -1)) != max_epochs:
            raise ValueError("new backbone training protocol is not recorded")
    return {
        "seed": job.seed,
        "checkpoint_reload": True,
        "checkpoint_metrics_match": True,
        "time_encoding": "within_day",
        "steps_per_day": observed_steps,
        "tod_buffer_matches_current_data": True,
        "dow_buffer_matches_current_data": True,
        "epochs_ran": epochs_ran,
        "max_epochs": max_epochs,
    }


def _assert_agcrn_head_protocol(system: str) -> None:
    stae = load_config(REPO / _config(system))
    agcrn = load_config(REPO / f"configs/agcrn_{system}.yaml")
    for key in ("train_ratio", "validation_ratio"):
        if float(stae["data"][key]) != float(agcrn["data"][key]):
            raise ValueError(f"STAEformer/AGCRN data split mismatch: {key}")
    if stae["data"]["prepared_path"] != agcrn["data"]["prepared_path"]:
        raise ValueError("STAEformer/AGCRN prepared data differ")
    for key in ("history_steps", "horizon_steps", "hidden_dim", "residual_bound", "correction_mode"):
        if stae["model"][key] != agcrn["model"][key]:
            raise ValueError(f"STAEformer/AGCRN head model mismatch: {key}")
    if float(stae["model"]["residual_bound"]) != 7.5:
        raise ValueError("R2-2 requires tau=7.5")
    if stae["training"] != agcrn["training"]:
        # Checkpoint/metrics destinations may differ; every fitted hyperparameter may not.
        ignored = {"checkpoint", "metrics"}
        left = {key: value for key, value in stae["training"].items() if key not in ignored}
        right = {key: value for key, value in agcrn["training"].items() if key not in ignored}
        if left != right:
            raise ValueError("STAEformer head training protocol differs from AGCRN base")


def _validate_head(job: Job) -> dict[str, object]:
    paths = run_paths(job.system, job.seed, source=job.source)
    _assert_agcrn_head_protocol(job.system)
    config = load_config(REPO / paths["config"])
    validate_head_artifacts(
        REPO / paths["checkpoint"], REPO / paths["metrics"],
        seed=job.seed, variant="base", residual_bound=7.5,
        hidden_dim=int(config["model"]["hidden_dim"]),
        learning_rate=float(config["training"]["learning_rate"]),
        validation_only=False,
        backbone_checkpoint_path=REPO / paths["backbone"],
    )
    checkpoint = torch.load(REPO / paths["checkpoint"], map_location="cpu")
    _assert_finite_tensors(checkpoint)
    validate_adapter_identity(checkpoint["backbone_config"], job.system)
    return {
        "seed": job.seed,
        "checkpoint_reload": True,
        "summary_metrics_match": True,
        "frozen_backbone_tensor_identity": True,
        "variant": "base",
        "residual_bound": 7.5,
        "hidden_dim": int(config["model"]["hidden_dim"]),
        "learning_rate": float(config["training"]["learning_rate"]),
        "head_protocol_matches_agcrn_base": True,
    }


def _metric_delta(actual: dict[str, float], reference: object) -> float:
    if not isinstance(reference, dict):
        raise ValueError("metric reference must be a mapping")
    deltas = []
    for key, value in actual.items():
        if key not in reference or isinstance(reference[key], bool) or not isinstance(
            reference[key], (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"missing/non-numeric reference metric: {key}")
        other = float(reference[key])
        if not math.isfinite(other):
            raise ValueError(f"non-finite reference metric: {key}")
        deltas.append(abs(float(value) - other))
    return max(deltas, default=0.0)


def _load_dump(path: str) -> dict[str, np.ndarray]:
    with np.load(REPO / path, allow_pickle=False) as payload:
        result = {name: np.asarray(payload[name]) for name in payload.files}
    required = {"prediction", "backbone", "correction", "target", "origins"}
    if not required <= set(result):
        raise ValueError(f"dump lacks {sorted(required - set(result))}: {path}")
    windows = len(result["origins"])
    if windows == 0:
        raise ValueError("empty test dump")
    for name in ("prediction", "backbone", "correction", "target"):
        if result[name].shape != result["target"].shape or len(result[name]) != windows:
            raise ValueError(f"dump shape mismatch: {path}.{name}")
        if not np.isfinite(result[name]).all():
            raise ValueError(f"non-finite dump array: {path}.{name}")
    return result


def _validate_dump(job: Job) -> dict[str, object]:
    paths = run_paths(job.system, job.seed, source=job.source)
    dumped = _load_dump(paths["dump"])
    metrics = _load_json(paths["metrics"])
    backbone_metrics = _load_json(paths["backbone_metrics"])
    report = _load_json(paths["dump_report"])
    expected_origins = _expected_test_origins(job.system)
    if not np.array_equal(dumped["origins"], expected_origins):
        raise ValueError("dump origins differ from the chronological test split")
    actual = flow_metrics(dumped["prediction"], dumped["target"])
    raw = flow_metrics(dumped["backbone"], dumped["target"])
    head_delta = _metric_delta(actual, metrics.get("test_metrics"))
    raw_delta = _metric_delta(raw, backbone_metrics.get("test_metrics"))
    timing = report.get("timing", {})
    if not isinstance(timing, dict) or str(job.seed) not in timing:
        raise ValueError("dump report lacks this seed")
    row = timing[str(job.seed)]
    report_delta = _metric_delta(
        {"station_score": actual["station_score"]},
        {"station_score": row.get("station_score")},
    )
    correction_delta = float(np.max(np.abs(
        dumped["prediction"]
        - np.clip(dumped["backbone"] + dumped["correction"], 0.0, None)
    )))
    if max(head_delta, raw_delta, report_delta) >= PARITY_TOLERANCE:
        raise ValueError("dump/training/report metric parity failed")
    if correction_delta >= PARITY_TOLERANCE:
        raise ValueError("dump prediction != backbone + correction")
    if job.source != "historical":
        if report.get("config") != paths["config"] or report.get("seeds") != [job.seed]:
            raise ValueError("new dump report provenance mismatch")
        if report.get("checkpoint_pattern") != paths["checkpoint"]:
            raise ValueError("new dump report checkpoint identity mismatch")
    return {
        "seed": job.seed,
        "origins_match_expected_test_split": True,
        "origins_sha256": hashlib.sha256(dumped["origins"].tobytes()).hexdigest(),
        "target_sha256": hashlib.sha256(dumped["target"].tobytes()).hexdigest(),
        "window_count": len(dumped["origins"]),
        "shape": list(dumped["prediction"].shape),
        "finite": True,
        "head_metric_max_abs_delta": head_delta,
        "raw_metric_max_abs_delta": raw_delta,
        "dump_report_station_score_abs_delta": report_delta,
        "prediction_reconstruction_max_abs_delta": correction_delta,
    }


def _provenance_variant(job: Job) -> str:
    return {
        "backbone": "staeformer_within_day",
        "head": "mars_base_tau7.5",
        "dump": "chronological_test_dump",
    }[job.stage]


def validate_job(job: Job, *, require_provenance: bool = True) -> dict[str, object]:
    for relative in [*job.inputs, *job.outputs]:
        if not (REPO / relative).is_file() or (REPO / relative).stat().st_size == 0:
            raise ValueError(f"missing/empty artifact: {relative}")
    audit = {
        "backbone": _validate_backbone,
        "head": _validate_head,
        "dump": _validate_dump,
    }[job.stage](job)
    _assert_finite_numbers(audit, job.name)
    if require_provenance:
        validate_provenance(
            REPO, job=job.name, variant=_provenance_variant(job), seeds=[job.seed],
            config=run_paths(job.system, job.seed, source=job.source)["config"],
            inputs=job.inputs, outputs=job.outputs, origins_parity=audit,
        )
    return audit


def _job_provenance_relative(job: Job) -> str:
    return str(provenance_path(REPO, job.name).relative_to(REPO))


def _write_job_provenance(job: Job, audit: dict[str, object], *, backfilled: bool) -> None:
    write_provenance(
        REPO, job=job.name, variant=_provenance_variant(job), seeds=[job.seed],
        config=run_paths(job.system, job.seed, source=job.source)["config"],
        inputs=job.inputs, outputs=job.outputs, origins_parity=audit,
        backfilled=backfilled,
        verification_method=(
            "historical read-only reuse after independent reload, adapter, origins, and metric parity validation"
            if backfilled else
            "fresh round1 output followed by reload, adapter/frozen-state, origins, parity, and SHA validation"
        ),
    )


def inventory(*, output: Path | None = INVENTORY_PATH) -> dict[str, object]:
    """Validate old arms and select exactly which seeds require new training."""
    rows: dict[str, object] = {system: {} for system in SYSTEMS}
    reused: list[str] = []
    for system in SYSTEMS:
        for seed in HISTORICAL_SEEDS:
            key = f"{system}/seed{seed}"
            jobs = [make_job(system, seed, stage, source="historical", gpu=0) for stage in ("backbone", "head", "dump")]
            try:
                audits = {}
                for job in jobs:
                    audit = validate_job(job, require_provenance=False)
                    _write_job_provenance(job, audit, backfilled=True)
                    validate_job(job)
                    audits[job.stage] = audit
            except Exception as error:
                rows[system][str(seed)] = {
                    "reuse": False, "source": "round1", "error": f"{type(error).__name__}: {error}",
                }
            else:
                reused.append(key)
                rows[system][str(seed)] = {
                    "reuse": True, "source": "historical", "read_only": True,
                    "paths": run_paths(system, seed, source="historical"),
                    "verification": audits,
                }
    missing = [
        f"{system}/seed{seed}" for system in SYSTEMS for seed in SEEDS[system]
        if not rows.get(system, {}).get(str(seed), {}).get("reuse", False)
    ]
    payload = {
        "arm": ARM,
        "created_at": _utc_now(),
        "coverage": {system: SEEDS[system] for system in SYSTEMS},
        "adapter": {
            "time_encoding": "within_day", "steps_per_day": EXPECTED_STEPS_PER_DAY,
            "legacy_omitted_time_encoding_interpreted_as": "within_day_only_after_buffer_validation",
            "panel_global_excluded": True,
        },
        "runs": rows,
        "historical_reuse": reused,
        "round1_training_required": missing,
        "counts": {
            "historical_runs_reused": len(reused),
            "new_backbone_and_head_runs": len(missing),
        },
        "historical_artifacts_modified": False,
    }
    if output is not None:
        save_json(REPO / output, payload)
    return payload


def _gpu_memory_used(gpu: int) -> int:
    result = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ], text=True)
    return int(result.strip().splitlines()[0])


def _wait_for_gpu(gpu: int, job_name: str) -> None:
    while True:
        used = _gpu_memory_used(gpu)
        if used <= GPU_MEMORY_LIMIT_MIB:
            print(f"GPU {gpu} free ({used} MiB); starting {job_name}", flush=True)
            return
        print(f"GPU {gpu} occupied ({used} MiB); delaying {job_name}", flush=True)
        time.sleep(60)


class QueueState:
    def __init__(
        self, total: int, jobs: list[Job], *, status_path: Path = STATUS_PATH,
        log_path: Path = QUEUE_LOG_PATH,
    ) -> None:
        self.path = status_path
        self.lock = threading.Lock()
        self.payload: dict[str, object] = {
            "pid": os.getpid(), "state": "running", "current_phase": "resume_validation",
            "total": total, "completed": 0, "failed": 0,
            "log_path": str(log_path), "status_path": str(status_path),
            "started_at": _utc_now(), "finished_at": None, "max_parallel": 4,
            "jobs": {
                job.name: {
                    "state": "pending", "phase": job.stage, "gpu": job.gpu,
                    "source": job.source, "command": job.command, "log_path": job.log,
                } for job in jobs
            },
        }
        self.save()

    def save(self) -> None:
        self.payload["updated_at"] = _utc_now()
        _assert_finite_numbers(self.payload, "status")
        save_json(REPO / self.path, self.payload)

    def phase(self, phase: str) -> None:
        with self.lock:
            self.payload["current_phase"] = phase
            self.save()

    def start(self, job_name: str) -> None:
        with self.lock:
            self.payload["jobs"][job_name].update({
                "state": "running", "started_at": _utc_now(), "reused": False,
            })
            self.save()

    def finish(
        self, job_name: str, *, reused: bool = False, error: str | None = None
    ) -> None:
        with self.lock:
            row = self.payload["jobs"][job_name]
            row["finished_at"] = _utc_now()
            if error is None:
                row["state"] = "completed"
                row["reused"] = reused
                row["validation_passed"] = True
                self.payload["completed"] = int(self.payload["completed"]) + 1
            else:
                row["state"] = "failed"
                row["validation_passed"] = False
                row["error"] = error
                self.payload["failed"] = int(self.payload["failed"]) + 1
            self.save()


def _append_job_log(job: Job, message: str) -> None:
    path = REPO / job.log
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== {_utc_now()} ===\nCOMMAND: {' '.join(job.command)}\n")
        handle.write(f"CUDA_VISIBLE_DEVICES={job.gpu}\n{message}\n")


def _execute_job(job: Job, state: QueueState, *, wait_for_gpu: bool = True) -> None:
    if job.source == "historical":
        raise ValueError("historical jobs are read-only and cannot be executed")
    if wait_for_gpu:
        _wait_for_gpu(job.gpu, job.name)
    state.start(job.name)
    _append_job_log(job, f"START {job.name}")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(job.gpu), "OMP_NUM_THREADS": "6",
        "MKL_NUM_THREADS": "6", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    try:
        with (REPO / job.log).open("a", encoding="utf-8") as handle:
            completed = subprocess.run(
                job.command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, check=False,
            )
        if completed.returncode:
            raise RuntimeError(f"command exited {completed.returncode}")
        audit = validate_job(job, require_provenance=False)
        _write_job_provenance(job, audit, backfilled=False)
        validate_job(job)
        _append_job_log(job, "COMPLETED after artifact/provenance validation")
        state.finish(job.name)
        print(f"completed {job.name}", flush=True)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        _append_job_log(job, f"FAILED {message}")
        state.finish(job.name, error=message)
        raise


def _reuse_or_pending(jobs: list[Job], state: QueueState) -> list[Job]:
    pending = []
    for job in jobs:
        try:
            audit = validate_job(job)
        except Exception as error:
            print(f"pending {job.name}: {error}", flush=True)
            pending.append(job)
        else:
            _append_job_log(job, "REUSED only after current SHA/parity/provenance validation\n" + json.dumps(audit, sort_keys=True))
            state.finish(job.name, reused=True)
            print(f"reused validated {job.name}", flush=True)
    return pending


def _run_serial_gpu_queues(jobs: list[Job], state: QueueState) -> None:
    groups = {gpu: [job for job in jobs if job.gpu == gpu] for gpu in sorted({job.gpu for job in jobs})}
    if len(groups) > 4:
        raise ValueError("at most four per-GPU workers are allowed")

    def drain(gpu_jobs: list[Job]) -> None:
        for job in gpu_jobs:
            _execute_job(job, state)

    with ThreadPoolExecutor(max_workers=max(1, len(groups))) as pool:
        futures = [pool.submit(drain, groups[gpu]) for gpu in groups]
        for future in as_completed(futures):
            future.result()


def _detailed_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    result: dict[str, object] = dict(flow_metrics(prediction, target))
    result["horizon"] = [
        flow_metrics(prediction[:, index], target[:, index])
        for index in range(prediction.shape[1])
    ]
    return result


def _error_series(dumped: dict[str, np.ndarray], basis: str) -> dict[str, np.ndarray]:
    if basis == "mars":
        prediction = dumped["prediction"]
    elif basis == "backbone_raw":
        prediction = dumped["backbone"]
    elif basis == "backbone_clipped":
        prediction = np.clip(dumped["backbone"], 0.0, None)
    else:
        raise ValueError(f"unknown prediction basis: {basis}")
    error = np.abs(np.asarray(prediction, dtype=np.float64) - np.asarray(dumped["target"], dtype=np.float64))
    return {
        "overall": error.mean(axis=(1, 2, 3)),
        "entry": error[..., 0].mean(axis=(1, 2)),
        "exit": error[..., 1].mean(axis=(1, 2)),
        **{
            f"horizon_{index + 1}": error[:, index].mean(axis=(1, 2))
            for index in range(error.shape[1])
        },
    }


def _paired_summary(
    differences: list[np.ndarray], *, replicates: int,
    rng: np.random.Generator, positive_favors: str,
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
        "per_seed": per_seed, "mean": mean,
        "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
        "ci95": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))],
        "block_length": max(1, int(np.ceil(min(map(len, differences)) ** (1.0 / 3.0)))),
        "positive_favors": positive_favors,
        "direction": f"{positive_favors}_better" if mean > 0 else f"{positive_favors}_worse" if mean < 0 else "no_difference",
    }


def _score_summary(values: list[float]) -> dict[str, object]:
    if not values or not np.isfinite(values).all():
        raise ValueError("score summary requires finite values")
    return {
        "per_seed": values, "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _selected_sources(inventory_report: dict[str, object]) -> dict[tuple[str, int], str]:
    sources = {}
    for system in SYSTEMS:
        for seed in SEEDS[system]:
            reuse = seed in HISTORICAL_SEEDS and bool(
                inventory_report.get("runs", {}).get(system, {}).get(str(seed), {}).get("reuse", False)
            )
            sources[(system, seed)] = "historical" if reuse else "round1"
    return sources


def agcrn_paths(system: str, seed: int) -> dict[str, str]:
    """Resolve the actual AGCRN base arm, including Hangzhou's s45 names."""
    if seed not in AGCRN_PAIR_SEEDS[system]:
        raise ValueError(f"AGCRN seed is outside the paired arm: {system} {seed}")
    hangzhou_s45 = system == "hangzhou" and seed in (4, 5)
    stem = "base" if hangzhou_s45 else "agcrn"
    report = (
        "outputs/preds/dump_report_hangzhou_s45.json" if hangzhou_s45
        else "outputs/preds/dump_report_hangzhou.json" if system == "hangzhou"
        else "outputs/preds/dump_report.json"
    )
    return {
        "config": f"configs/agcrn_{system}.yaml",
        "backbone": f"checkpoints/agcrn_{system}_seed{seed}.pt",
        "checkpoint": f"checkpoints/mars_flow_{stem}_{system}_seed{seed}.pt",
        "metrics": f"outputs/metrics_{stem}_{system}_seed{seed}.json",
        "dump": f"outputs/preds/agcrn_{system}_seed{seed}.npz",
        "dump_report": report,
    }


def _agcrn_input_paths() -> list[str]:
    return [
        path
        for system in SYSTEMS for seed in AGCRN_PAIR_SEEDS[system]
        for path in agcrn_paths(system, seed).values()
    ]


def _validate_agcrn_dump(system: str, seed: int) -> dict[str, np.ndarray]:
    paths = agcrn_paths(system, seed)
    dumped = _load_dump(paths["dump"])
    if not np.array_equal(dumped["origins"], _expected_test_origins(system)):
        raise ValueError(f"AGCRN origins mismatch: {system} seed {seed}")
    config = load_config(REPO / paths["config"])
    validate_head_artifacts(
        REPO / paths["checkpoint"], REPO / paths["metrics"], seed=seed,
        variant="base", residual_bound=7.5,
        hidden_dim=int(config["model"]["hidden_dim"]),
        learning_rate=float(config["training"]["learning_rate"]),
        validation_only=False, backbone_checkpoint_path=REPO / paths["backbone"],
        allow_legacy_base=True,
    )
    metrics = _load_json(paths["metrics"])
    actual = flow_metrics(dumped["prediction"], dumped["target"])
    delta = _metric_delta(actual, metrics.get("test_metrics"))
    report = _load_json(paths["dump_report"])
    report_delta = _metric_delta(
        {"station_score": actual["station_score"]},
        {"station_score": report.get("timing", {}).get(str(seed), {}).get("station_score")},
    )
    if max(delta, report_delta) >= PARITY_TOLERANCE:
        raise ValueError(f"AGCRN checkpoint/dump/metrics/report parity failed: {system} seed {seed}")
    return dumped


def analyze(
    *, replicates: int = 10000, output: Path | None = REPORT_PATH
) -> dict[str, object]:
    inventory_report = _load_json(INVENTORY_PATH)
    sources = _selected_sources(inventory_report)
    rng = np.random.default_rng(RNG_SEED)
    report: dict[str, object] = {
        "schema_version": 1,
        "arm": ARM,
        "created_at": _utc_now(),
        "coverage": {system: SEEDS[system] for system in SYSTEMS},
        "agcrn_pair_coverage": AGCRN_PAIR_SEEDS,
        "protocol": {
            "backbone": "official STAEformer with repaired within-day TOD and calendar DOW",
            "steps_per_day": EXPECTED_STEPS_PER_DAY,
            "panel_global_used": False,
            "head": "MARS base on frozen backbone",
            "residual_bound": 7.5,
            "split_and_training_protocol": "same as AGCRN base; chronological 0.7/0.1/0.2",
            "self_difference": "STAEformer backbone loss minus MARS loss; positive favors MARS",
            "agcrn_difference": "AGCRN loss minus STAEformer loss; positive favors STAEformer",
            "bootstrap": "two-stage seed and circular moving-block; block=ceil(n_win^(1/3))",
            "replicates": replicates, "rng_seed": RNG_SEED,
            "agcrn_primary_pairing": "Shanghai and Hangzhou both use five same-seed AGCRN base runs",
            "old_three_seed_means_mixed_into_new_five_seed_summary": False,
            "paper_main_backbone_changed": False,
        },
        "systems": {},
    }
    all_passed: list[bool] = []
    for system in SYSTEMS:
        run_rows: dict[str, object] = {}
        self_differences = {"backbone_raw": [], "backbone_clipped": []}
        agcrn_differences = {"backbone_raw": [], "backbone_clipped": [], "mars": []}
        agcrn_rows: dict[str, object] = {}
        scores = {"backbone_raw": [], "backbone_clipped": [], "mars": []}
        for seed in SEEDS[system]:
            source = sources[(system, seed)]
            paths = run_paths(system, seed, source=source)
            audits = {}
            provenance_dependencies = {}
            for stage in ("backbone", "head", "dump"):
                job = make_job(system, seed, stage, source=source, gpu=0)
                audits[stage] = validate_job(job)
                relative_provenance = _job_provenance_relative(job)
                provenance_dependencies[stage] = {
                    "path": relative_provenance,
                    "sha256": file_sha256(REPO / relative_provenance),
                }
            dumped = _load_dump(paths["dump"])
            bases = {
                "backbone_raw": dumped["backbone"],
                "backbone_clipped": np.clip(dumped["backbone"], 0.0, None),
                "mars": dumped["prediction"],
            }
            detailed = {
                basis: _detailed_metrics(values, dumped["target"])
                for basis, values in bases.items()
            }
            for basis in scores:
                scores[basis].append(float(detailed[basis]["station_score"]))
            mars_errors = _error_series(dumped, "mars")
            for basis in self_differences:
                self_differences[basis].append(
                    _error_series(dumped, basis)["overall"] - mars_errors["overall"]
                )
            run_rows[str(seed)] = {
                "seed": seed, "source": source, "paths": paths,
                "backbone_sha256": file_sha256(REPO / paths["backbone"]),
                "checkpoint_sha256": file_sha256(REPO / paths["checkpoint"]),
                "metrics_sha256": file_sha256(REPO / paths["metrics"]),
                "dump_sha256": file_sha256(REPO / paths["dump"]),
                "metrics": detailed,
                "entry_exit_and_horizon_included": True,
                "verification": audits,
                "provenance_dependencies": provenance_dependencies,
                "passed": True,
            }
            all_passed.append(True)
            if seed in AGCRN_PAIR_SEEDS[system]:
                agcrn = _validate_agcrn_dump(system, seed)
                if not np.array_equal(dumped["origins"], agcrn["origins"]):
                    raise ValueError(f"AGCRN/STAEformer origins differ: {system} seed {seed}")
                if not np.array_equal(dumped["target"], agcrn["target"]):
                    raise ValueError(f"AGCRN/STAEformer targets differ: {system} seed {seed}")
                pair_row = {"origins_match": True, "targets_match": True}
                for basis in agcrn_differences:
                    difference = (
                        _error_series(agcrn, basis)["overall"] - _error_series(dumped, basis)["overall"]
                    )
                    agcrn_differences[basis].append(difference)
                    pair_row[f"{basis}_agcrn_minus_staeformer"] = float(difference.mean())
                agcrn_rows[str(seed)] = pair_row
                all_passed.append(True)
            print(f"verified {system} seed {seed} ({source})", flush=True)
            del dumped
        self_paired = {
            basis: _paired_summary(
                values, replicates=replicates, rng=rng, positive_favors="mars"
            ) for basis, values in self_differences.items()
        }
        agcrn_paired = {
            basis: _paired_summary(
                values, replicates=replicates, rng=rng, positive_favors="staeformer"
            ) for basis, values in agcrn_differences.items()
        }
        report["systems"][system] = {
            "seeds": SEEDS[system], "runs": run_rows,
            "five_seed_score_summary": {
                basis: _score_summary(values) for basis, values in scores.items()
            },
            "paired_backbone_minus_mars_overall": self_paired,
            "paired_agcrn_minus_staeformer_overall": agcrn_paired,
            "agcrn_paired_runs": agcrn_rows,
        }
    report["verification"] = {
        "all_passed": bool(len(all_passed) == 20 and all(all_passed)),
        "formal_staeformer_runs": 10,
        "five_seed_coverage": {system: SEEDS[system] for system in SYSTEMS},
        "agcrn_paired_runs": 10,
        "checkpoint_reload_and_frozen_identity": True,
        "adapter_and_time_buffers_validated": True,
        "prediction_origins_targets_and_metric_parity": True,
        "current_input_sha_and_provenance_validated": True,
        "parity_tolerance": PARITY_TOLERANCE,
    }
    _assert_finite_numbers(report, "final_report")
    if not report["verification"]["all_passed"]:
        raise ValueError("R2-2 verification failed; final report not written")
    if output is not None:
        save_json(REPO / output, report)
        print(f"saved five-seed analysis to {output}", flush=True)
    return report


def _hash_existing(paths: list[str], *, require_all: bool) -> dict[str, str]:
    result = {}
    for relative in sorted(set(paths)):
        path = REPO / relative
        if path.is_file():
            result[relative] = file_sha256(path)
        elif require_all:
            raise FileNotFoundError(f"manifest artifact missing: {relative}")
    return result


def _validate_final_provenance_closure(
    report: dict[str, object], jobs: list[Job]
) -> None:
    """Bind finalization to the exact 30 provenance files consumed by analysis."""
    for job in jobs:
        relative = _job_provenance_relative(job)
        try:
            row = report["systems"][job.system]["runs"][str(job.seed)]
            dependency = row["provenance_dependencies"][job.stage]
        except (KeyError, TypeError) as error:
            raise ValueError(f"analysis omitted provenance dependency: {job.name}") from error
        if dependency.get("path") != relative or not isinstance(dependency.get("sha256"), str):
            raise ValueError(f"analysis provenance identity mismatch: {job.name}")
        path = REPO / relative
        if not path.is_file():
            raise FileNotFoundError(f"required analysis provenance missing: {relative}")
        # Revalidate current artifact/input hashes, then reject even a semantically
        # irrelevant provenance edit that occurred after the analysis consumed it.
        validate_job(job)
        if file_sha256(path) != dependency["sha256"]:
            raise ValueError(f"provenance content changed after analysis: {job.name}")


def _write_manifest(
    state: QueueState, inventory_report: dict[str, object], jobs: list[Job],
    *, final: bool,
) -> None:
    report = _load_json(REPORT_PATH) if final else None
    if final and not report["verification"]["all_passed"]:
        raise ValueError("manifest requires verified final analysis")
    if final:
        _validate_final_provenance_closure(report, jobs)
    provenance_dependencies = [_job_provenance_relative(job) for job in jobs]
    inputs = (
        [path for job in jobs for path in job.inputs]
        + _agcrn_input_paths() + provenance_dependencies
        + [str(INVENTORY_PATH), str(SMOKE_REPORT_PATH)]
    )
    outputs = (
        [path for job in jobs for path in job.outputs]
        + provenance_dependencies + [str(INVENTORY_PATH), str(SMOKE_REPORT_PATH)]
    )
    if final:
        # The report is an analysis output and a direct manifest input.
        inputs.append(str(REPORT_PATH))
        outputs.append(str(REPORT_PATH))
    stae_configs = {system: load_config(REPO / _config(system)) for system in SYSTEMS}
    agcrn_configs = {system: load_config(REPO / f"configs/agcrn_{system}.yaml") for system in SYSTEMS}
    payload = {
        "schema_version": 1, "arm": ARM,
        "created_at": _utc_now(),
        "status": "completed" if final else "running",
        "queue_pid": os.getpid(),
        "status_file": str(STATUS_PATH), "queue_log": str(QUEUE_LOG_PATH),
        "coverage": {system: SEEDS[system] for system in SYSTEMS},
        "agcrn_pair_coverage": AGCRN_PAIR_SEEDS,
        "agcrn_input_paths": {
            f"{system}/seed{seed}": agcrn_paths(system, seed)
            for system in SYSTEMS for seed in AGCRN_PAIR_SEEDS[system]
        },
        "inventory": inventory_report,
        "job_matrix": [
            {**asdict(job), "cuda_visible_devices": str(job.gpu),
             "queue_state": state.payload["jobs"][job.name]["state"]}
            for job in jobs
        ],
        "actual_commands": [
            {"job": job.name, "command": job.command, "log": job.log,
             "cuda_visible_devices": str(job.gpu),
             "execution": state.payload["jobs"][job.name]["state"],
             "reused": state.payload["jobs"][job.name].get("reused", False)}
            for job in jobs
        ],
        "smoke": _load_json(SMOKE_REPORT_PATH),
        "hyperparameters": {
            system: {
                "config": _config(system), "staeformer": stae_configs[system],
                "agcrn_base_reference": agcrn_configs[system],
                "adapter_time_encoding": "within_day",
                "steps_per_day": EXPECTED_STEPS_PER_DAY[system],
                "tau": 7.5, "backbone_frozen_for_head": True,
            } for system in SYSTEMS
        },
        "gpu_preflight_mib": [_gpu_memory_used(gpu) for gpu in range(torch.cuda.device_count())],
        "max_parallel": 4, "per_gpu_serial_workers": True,
        "inputs_sha256": _hash_existing(inputs, require_all=final),
        "artifacts_sha256": _hash_existing(outputs, require_all=final),
        "analysis": str(REPORT_PATH),
        "verification": report.get("verification") if report else {"final_analysis_pending": True},
        "code_diff_sha256": code_diff_sha256(REPO),
        "historical_inputs_read_only": True,
        "new_outputs_only_under": "outputs/round1",
        "manuscript_modified": False,
        "third_party_modified": False,
        "commits_or_pushes_created": False,
        "no_staged_files": subprocess.run(
            ["git", "diff", "--cached", "--quiet"], cwd=WORKTREE, check=False
        ).returncode == 0,
        "resume_policy": "reuse only after reload, finite/schema, adapter, parity, current input/output SHA, and code-diff checks",
    }
    _assert_finite_numbers(payload, "manifest")
    save_json(REPO / MANIFEST_PATH, payload)


def run_smoke(system: str = "shanghai", seed: int = 4, gpu: int = 0) -> None:
    if seed in HISTORICAL_SEEDS:
        raise ValueError("smoke must exercise one missing seed (4 or 5)")
    inventory()
    if _gpu_memory_used(gpu) > GPU_MEMORY_LIMIT_MIB:
        raise RuntimeError(f"GPU {gpu} is occupied before smoke")
    jobs = [make_job(system, seed, stage, source="smoke", gpu=gpu) for stage in ("backbone", "head", "dump")]
    state = QueueState(
        len(jobs), jobs, status_path=SMOKE_STATUS_PATH, log_path=SMOKE_QUEUE_LOG_PATH
    )
    try:
        pending = _reuse_or_pending(jobs, state)
        for job in pending:
            _execute_job(job, state)
        audits = {job.stage: validate_job(job) for job in jobs}
        smoke = {
            "all_passed": True, "system": system, "seed": seed,
            "scope": "one-epoch backbone smoke plus complete head/dump/parity path; not a formal training result",
            "created_at": _utc_now(),
            "adapter": {"time_encoding": "within_day", "steps_per_day": EXPECTED_STEPS_PER_DAY[system]},
            "verification": audits,
            "commands": [
                {"job": job.name, "command": job.command, "log": job.log,
                 "cuda_visible_devices": str(job.gpu)} for job in jobs
            ],
            "formal_seed_reused_from_smoke": False,
        }
        save_json(REPO / SMOKE_REPORT_PATH, smoke)
        state.payload["state"] = "completed"
        state.payload["current_phase"] = "completed"
        state.payload["finished_at"] = _utc_now()
        state.save()
        print(f"SMOKE PASSED: {SMOKE_REPORT_PATH}", flush=True)
    except Exception as error:
        state.payload["state"] = "failed"
        state.payload["current_phase"] = "failed"
        state.payload["error"] = f"{type(error).__name__}: {error}"
        state.payload["finished_at"] = _utc_now()
        state.save()
        save_json(REPO / SMOKE_REPORT_PATH, {
            "all_passed": False, "error": str(error), "created_at": _utc_now(),
        })
        raise


def run_formal(*, replicates: int = 10000) -> None:
    smoke = _load_json(SMOKE_REPORT_PATH)
    if not smoke.get("all_passed"):
        raise RuntimeError("formal queue requires the missing-seed smoke to pass")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("at least one GPU is required")
    inventory_report = inventory()
    sources = _selected_sources(inventory_report)
    new_runs = [
        (system, seed) for system in SYSTEMS for seed in SEEDS[system]
        if sources[(system, seed)] == "round1"
    ]
    gpu_count = min(4, torch.cuda.device_count(), max(1, len(new_runs)))
    gpu_for_run = {run: index % gpu_count for index, run in enumerate(new_runs)}
    jobs = [
        make_job(
            system, seed, stage, source=sources[(system, seed)],
            gpu=gpu_for_run.get((system, seed), 0),
        )
        for system in SYSTEMS for seed in SEEDS[system]
        for stage in ("backbone", "head", "dump")
    ]
    state = QueueState(len(jobs) + 2, jobs)
    try:
        pending = _reuse_or_pending(jobs, state)
        state.phase("backbone_head_dump")
        _write_manifest(state, inventory_report, jobs, final=False)
        _run_serial_gpu_queues(pending, state)
        state.phase("paired_analysis")
        state.payload["jobs"]["paired_analysis"] = {
            "state": "running", "phase": "paired_analysis", "command": [
                sys.executable, "scripts/staeformer_primary.py", "analyze",
                "--replicates", str(replicates),
            ], "log_path": str(QUEUE_LOG_PATH),
        }
        state.save()
        analyze(replicates=replicates)
        state.finish("paired_analysis")
        state.payload["jobs"]["manifest"] = {
            "state": "running", "phase": "manifest", "command": [
                sys.executable, "scripts/staeformer_primary.py", "formal",
            ], "log_path": str(QUEUE_LOG_PATH),
        }
        state.phase("manifest")
        # Publish the final manifest only after every artifact and hash validates.
        state.payload["jobs"]["manifest"].update({
            "state": "completed", "validation_passed": True,
            "finished_at": _utc_now(), "reused": False,
        })
        state.payload["completed"] = int(state.payload["completed"]) + 1
        state.payload["state"] = "completed"
        state.payload["current_phase"] = "completed"
        state.payload["finished_at"] = _utc_now()
        _write_manifest(state, inventory_report, jobs, final=True)
        state.save()
        print("R2-2 formal queue completed and verified", flush=True)
    except Exception as error:
        failed_phase = str(state.payload.get("current_phase"))
        if failed_phase in {"paired_analysis", "manifest"}:
            row = state.payload["jobs"].get(failed_phase, {})
            if row.get("state") == "completed":
                state.payload["completed"] = int(state.payload["completed"]) - 1
            if row.get("state") in {"running", "completed"}:
                state.finish(failed_phase, error=f"{type(error).__name__}: {error}")
        state.payload["state"] = "failed"
        state.payload["current_phase"] = "failed"
        state.payload["error"] = f"{type(error).__name__}: {error}"
        state.payload["finished_at"] = _utc_now()
        state.save()
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("inventory", help="validate historical within-day seeds 1--3")
    smoke = subparsers.add_parser("smoke", help="one missing-seed minimal backbone + full head/dump smoke")
    smoke.add_argument("--system", choices=SYSTEMS, default="shanghai")
    smoke.add_argument("--seed", type=int, default=4)
    smoke.add_argument("--gpu", type=int, default=0)
    formal = subparsers.add_parser("formal", help="run the detached five-seed queue")
    formal.add_argument("--replicates", type=int, default=10000)
    analysis = subparsers.add_parser("analyze", help="validate all runs and compute paired CIs")
    analysis.add_argument("--replicates", type=int, default=10000)
    analysis.add_argument("--output", type=Path, default=REPORT_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.action == "inventory":
        result = inventory()
        print(json.dumps(result["counts"], sort_keys=True))
    elif args.action == "smoke":
        run_smoke(args.system, args.seed, args.gpu)
    elif args.action == "formal":
        run_formal(replicates=args.replicates)
    else:
        analyze(replicates=args.replicates, output=args.output)


if __name__ == "__main__":
    main()
