"""Smoke, manifest, and resumable four-GPU queue for Round-1 Batch 2."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import torch

from mars_flow.data import chronological_splits, load_prepared_data
from mars_flow.metrics import flow_metrics
from mars_flow.utils import load_config, save_json
from scripts.round1_provenance import (
    actual_od_cache_input,
    provenance_path,
    validate_provenance,
    write_provenance,
)

REPO = Path(__file__).resolve().parents[1]
WORKTREE = REPO.parents[1]
ROUND1 = Path("outputs/round1")
LOG_ROOT = ROUND1 / "logs/batch2"
STATUS_PATH = LOG_ROOT / "status.json"
QUEUE_LOG = LOG_ROOT / "queue.log"
SMOKE_PATH = ROUND1 / "json/batch2_smoke.json"
MANIFEST_PATH = ROUND1 / "json/batch2_run_manifest.json"
GPU_MEMORY_LIMIT_MIB = 512


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_json(path: Path, payload: object) -> None:
    save_json(path, payload)


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _assert_round1_output(relative: str) -> None:
    path = Path(relative)
    if (
        path.is_absolute() or len(path.parts) < 3
        or path.parts[:2] != ("outputs", "round1") or ".." in path.parts
    ):
        raise ValueError(f"output must be relative to outputs/round1: {relative}")


@dataclass
class Job:
    name: str
    command: list[str]
    log: str
    outputs: list[str]
    inputs: list[str] = field(default_factory=list)
    resource: str = "gpu"
    arm: str = "analysis"
    config: str | None = None
    seeds: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        for output in self.outputs:
            _assert_round1_output(output)
        _assert_round1_output(self.log)

    def manifest_row(self) -> dict[str, object]:
        row = asdict(self)
        row["device"] = "cuda:<allocated>" if self.resource == "gpu" else "cpu"
        return row


def _tag(tier: str, system: str) -> str:
    if tier == "agcrn":
        return f"agcrn_{system}"
    return {"shanghai": "grush", "hangzhou": "gruhz"}[system]


def _config(tier: str, system: str) -> str:
    if tier == "agcrn":
        return f"configs/agcrn_{system}.yaml"
    return "configs/mars_flow.yaml" if system == "shanghai" else "configs/hangzhou.yaml"


def _backbone(tier: str, system: str, seed: int) -> str:
    family = "agcrn" if tier == "agcrn" else "gru"
    return f"checkpoints/{family}_{system}_seed{seed}.pt"


def _cache(system: str) -> str:
    stem = "metroflow" if system == "shanghai" else "hz_metroflow"
    return f"outputs/round1/cache/od_prior_{stem}.npz"


def _prepared_data(config_path: str) -> str:
    return str(load_config(REPO / config_path)["data"]["prepared_path"])


def _actual_cache_input(config_path: str, system: str) -> str | None:
    config = load_config(REPO / config_path)
    if not (REPO / config["data"]["od_path"]).exists():
        return None
    return actual_od_cache_input(REPO, config_path, REPO / _cache(system))


def training_job(arm: str, tier: str, system: str, seed: int) -> Job:
    tag = _tag(tier, system)
    prefix = f"{arm}_{tag}"
    checkpoint = f"outputs/round1/checkpoints/{arm}/{prefix}_seed{seed}.pt"
    metrics = f"outputs/round1/metrics/{arm}/{prefix}_seed{seed}.json"
    config = _config(tier, system)
    backbone = _backbone(tier, system, seed)
    command = [
        sys.executable, "train.py",
        "--config", config,
        "--seed", str(seed),
        "--variant", "no_od" if arm == "no_od" else "base",
        "--backbone-checkpoint", backbone,
        "--checkpoint", checkpoint,
        "--metrics", metrics,
        "--od-cache", _cache(system),
    ]
    if arm == "fixed15":
        command += ["--residual-bound", "15"]
    return Job(
        name=f"train_{prefix}_seed{seed}",
        command=command,
        log=f"outputs/round1/logs/batch2/jobs/train_{prefix}_seed{seed}.log",
        outputs=[checkpoint, metrics],
        inputs=[
            config, backbone, _prepared_data(config),
            *([cache] if (cache := _actual_cache_input(config, system)) else []),
        ],
        arm=arm,
        config=config,
        seeds=[seed],
    )


def hpo_job(*, smoke: bool = False) -> Job:
    output = (
        "outputs/round1/smoke/batch2/hpo_selection.json"
        if smoke else "outputs/round1/json/hpo_validation_only.json"
    )
    final_output = (
        "outputs/round1/smoke/batch2/hpo_final.json"
        if smoke else "outputs/round1/json/hpo_validation_only_final_test.json"
    )
    command = [
        sys.executable, "scripts/hpo_study.py", "--validation-only",
        "--python", sys.executable,
        "--hidden-dim", "128", "--learning-rate", "0.001",
        "--output", output,
        "--metrics-dir", "outputs/round1/metrics/hpo_validation_only",
        "--checkpoint-dir", "outputs/round1/checkpoints/hpo_validation_only",
        "--log-dir", "outputs/round1/logs/batch2/hpo",
        "--od-cache", "outputs/round1/cache/od_prior_metroflow.npz",
        "--final-evaluation-output", final_output,
    ]
    if smoke:
        command += [
            "--final-metrics-dir", "outputs/round1/smoke/batch2/hpo_metrics",
            "--taus", "10", "--seeds", "1",
        ]
        taus, seeds = [10.0], [1]
    else:
        command += ["--taus", "5", "7.5", "10", "--seeds", "1", "2", "3"]
        taus, seeds = [5.0, 7.5, 10.0], [1, 2, 3]
    outputs = [output]
    for tau in taus:
        for seed in seeds:
            tag = f"tau{tau:g}_seed{seed}"
            outputs += [
                f"outputs/round1/checkpoints/hpo_validation_only/candidate_{tag}.pt",
                f"outputs/round1/metrics/hpo_validation_only/metrics_{tag}.json",
            ]
    outputs.append(final_output)
    return Job(
        name="smoke_hpo_validation_only" if smoke else "hpo_validation_only",
        command=command,
        log=(
            "outputs/round1/logs/batch2/smoke/hpo.log"
            if smoke else "outputs/round1/logs/batch2/jobs/hpo_validation_only.log"
        ),
        outputs=outputs,
        inputs=[
            "configs/agcrn_shanghai.yaml", "data/metroflow.npz",
            _actual_cache_input("configs/agcrn_shanghai.yaml", "shanghai") or _cache("shanghai"),
            *[f"checkpoints/agcrn_shanghai_seed{seed}.pt" for seed in seeds],
            *[output],
            *[value for value in outputs if "/candidate_" in value or "/metrics_tau" in value],
        ],
        arm="hpo_validation_only",
        config="configs/agcrn_shanghai.yaml",
        seeds=seeds,
    )


def controls_job(system: str, *, smoke: bool = False) -> Job:
    seeds = [1] if smoke else ([1, 2, 3, 4, 5] if system == "shanghai" else [1, 2, 3])
    output = (
        f"outputs/round1/smoke/batch2/controls_{system}.json"
        if smoke else f"outputs/round1/json/controls_independent_tuning_{system}.json"
    )
    diff_pattern = (
        f"outputs/round1/smoke/batch2/preds/controls_{system}_seed{{seed}}_diffs.npz"
        if smoke else
        f"outputs/round1/preds/controls_independent_tuning/controls_{system}_seed{{seed}}_diffs.npz"
    )
    command = [
        sys.executable, "scripts/controls_study.py",
        "--config", f"configs/agcrn_{system}.yaml",
        "--system", system,
        "--seeds", *map(str, seeds),
        "--head-prefix", "mars_flow_agcrn",
        "--dump-prefix", f"agcrn_{system}",
        "--residual-bound", "7.5",
        "--replicates", "32" if smoke else "10000",
        "--output", output,
        "--device", "cpu",
        "--checkpoint-pattern", f"checkpoints/mars_flow_agcrn_{system}_seed{{seed}}.pt",
        "--dump-pattern", f"outputs/preds/agcrn_{system}_seed{{seed}}.npz",
        "--diff-output-pattern", diff_pattern,
    ]
    outputs = [output] + [diff_pattern.format(seed=seed) for seed in seeds]
    inputs = [f"configs/agcrn_{system}.yaml", _prepared_data(f"configs/agcrn_{system}.yaml")]
    for seed in seeds:
        inputs += [
            f"checkpoints/mars_flow_agcrn_{system}_seed{seed}.pt",
            f"outputs/preds/agcrn_{system}_seed{seed}.npz",
        ]
    return Job(
        name=f"smoke_controls_{system}" if smoke else f"controls_independent_{system}",
        command=command,
        log=(
            f"outputs/round1/logs/batch2/smoke/controls_{system}.log"
            if smoke else f"outputs/round1/logs/batch2/jobs/controls_independent_{system}.log"
        ),
        outputs=outputs,
        inputs=inputs,
        resource="cpu",
        arm="controls_independent_tuning",
        config=f"configs/agcrn_{system}.yaml",
        seeds=seeds,
    )


def dump_job(arm: str, tier: str, system: str, seeds: list[int]) -> Job:
    tag = _tag(tier, system)
    prefix = f"{arm}_{tag}"
    config = _config(tier, system)
    command = [
        sys.executable, "scripts/dump_test_predictions.py",
        "--config", config,
        "--seeds", *map(str, seeds),
        "--checkpoint-pattern", f"outputs/round1/checkpoints/{arm}/{prefix}_seed{{seed}}.pt",
        "--output-dir", f"outputs/round1/preds/{arm}",
        "--output-prefix", prefix,
        "--report-name", f"{prefix}_dump_report.json",
    ]
    return Job(
        name=f"dump_{prefix}",
        command=command,
        log=f"outputs/round1/logs/batch2/jobs/dump_{prefix}.log",
        outputs=[f"outputs/round1/preds/{arm}/{prefix}_seed{seed}.npz" for seed in seeds]
        + [f"outputs/round1/preds/{arm}/{prefix}_dump_report.json"],
        inputs=[config, _prepared_data(config)] + [
            value for seed in seeds for value in (
                f"outputs/round1/checkpoints/{arm}/{prefix}_seed{seed}.pt",
                f"outputs/round1/metrics/{arm}/{prefix}_seed{seed}.json",
                _backbone("gru" if "gru" in tag else "agcrn", system, seed),
            )
        ],
        arm=arm,
        config=config,
        seeds=seeds,
    )


def analysis_job(tier: str, system: str, seeds: list[int]) -> Job:
    tag = _tag(tier, system)
    variants = (
        ["station_bound", "station_horizon_bound", "spatial_station_bound"]
        if tier == "agcrn" else ["station_bound"]
    )
    output = f"outputs/round1/json/fixed_tau15_vs_learned_bounds_{tag}.json"
    command = [
        sys.executable, "scripts/round1_batch2_analysis.py", "fixed15",
        "--system", system, "--tier", tier,
        "--seeds", *map(str, seeds),
        "--variants", *variants,
        "--replicates", "10000", "--device", "cuda:0",
        "--output", output,
    ]
    return Job(
        name=f"analysis_fixed15_{tag}", command=command,
        log=f"outputs/round1/logs/batch2/jobs/analysis_fixed15_{tag}.log",
        outputs=[output],
        inputs=[_config(tier, system), _prepared_data(_config(tier, system))]
        + [f"outputs/round1/preds/fixed15/fixed15_{tag}_dump_report.json"]
        + [
            value for seed in seeds for value in (
                f"outputs/round1/preds/fixed15/fixed15_{tag}_seed{seed}.npz",
                f"outputs/round1/metrics/fixed15/fixed15_{tag}_seed{seed}.json",
            )
        ] + [
            f"checkpoints/mars_flow_{variant}_{system if tier == 'agcrn' else tag}_seed{seed}.pt"
            for variant in variants for seed in seeds
        ],
        arm="fixed15", config=_config(tier, system), seeds=seeds,
    )


def weak_analysis_smoke_job(system: str) -> Job:
    job = analysis_job("gru", system, [2])
    tag = _tag("gru", system)
    output = f"outputs/round1/smoke/batch2/weak_paired_{system}.json"
    job.name = f"smoke_analysis_fixed15_{tag}"
    job.outputs = [output]
    job.command[job.command.index("--output") + 1] = output
    job.command[job.command.index("--replicates") + 1] = "32"
    job.log = f"outputs/round1/logs/batch2/smoke/weak_paired_{system}.log"
    return job


def no_od_analysis_job(seeds: list[int]) -> Job:
    output = "outputs/round1/json/no_od_vs_base_no_context.json"
    command = [
        sys.executable, "scripts/round1_batch2_analysis.py", "no_od",
        "--system", "shanghai", "--tier", "agcrn",
        "--seeds", *map(str, seeds), "--replicates", "10000",
        "--device", "cuda:0", "--output", output,
    ]
    return Job(
        name="analysis_no_od", command=command,
        log="outputs/round1/logs/batch2/jobs/analysis_no_od.log",
        outputs=[output],
        inputs=["configs/agcrn_shanghai.yaml", "data/metroflow.npz",
                "outputs/round1/preds/no_od/no_od_agcrn_shanghai_dump_report.json"]
        + [
            value for seed in seeds for value in (
                f"outputs/round1/preds/no_od/no_od_agcrn_shanghai_seed{seed}.npz",
                f"outputs/round1/checkpoints/no_od/no_od_agcrn_shanghai_seed{seed}.pt",
                f"outputs/round1/metrics/no_od/no_od_agcrn_shanghai_seed{seed}.json",
                f"outputs/preds/agcrn_shanghai_seed{seed}.npz",
                f"checkpoints/mars_flow_no_context_shanghai_seed{seed}.pt",
            )
        ],
        arm="no_od", config="configs/agcrn_shanghai.yaml", seeds=seeds,
    )


def build_formal_phases() -> list[tuple[str, list[Job], str]]:
    groups = [
        ("agcrn", "shanghai", [1, 2, 3, 4, 5]),
        ("agcrn", "hangzhou", [1, 2, 3]),
        ("gru", "shanghai", [2, 3, 4, 5]),
        ("gru", "hangzhou", [2, 3]),
    ]
    fixed = [training_job("fixed15", tier, system, seed) for tier, system, seeds in groups for seed in seeds]
    no_od = [training_job("no_od", "agcrn", "shanghai", seed) for seed in range(1, 6)]
    dumps = [dump_job("fixed15", tier, system, seeds) for tier, system, seeds in groups]
    dumps.append(dump_job("no_od", "agcrn", "shanghai", [1, 2, 3, 4, 5]))
    analyses = [analysis_job(tier, system, seeds) for tier, system, seeds in groups]
    analyses.append(no_od_analysis_job([1, 2, 3, 4, 5]))
    return [
        ("training", fixed + no_od + [hpo_job()], "gpu"),
        ("dumps", dumps, "gpu"),
        ("paired_analysis", analyses, "gpu"),
        ("controls", [controls_job("shanghai"), controls_job("hangzhou")], "cpu"),
    ]


class QueueState:
    def __init__(self, total_jobs: int) -> None:
        self.lock = threading.Lock()
        self.payload: dict[str, object] = {
            "pid": os.getpid(),
            "state": "running",
            "started_at": _utc_now(),
            "finished_at": None,
            "total_jobs": total_jobs,
            "completed_jobs": 0,
            "failed_jobs": 0,
            "log_path": str(QUEUE_LOG),
            "jobs": {},
        }
        self.write()

    def write(self) -> None:
        _save_json(REPO / STATUS_PATH, self.payload)

    def start(self, job: Job, device: str) -> None:
        with self.lock:
            self.payload["jobs"][job.name] = {
                "state": "running", "device": device,
                "started_at": _utc_now(), "finished_at": None,
                "log_path": job.log, "command": job.command,
            }
            self.write()

    def finish(
        self, job: Job, *, reused: bool = False, error: str | None = None,
        validated_outputs: list[str] | None = None,
    ) -> None:
        with self.lock:
            row = self.payload["jobs"][job.name]
            row["state"] = "failed" if error else "completed"
            row["finished_at"] = _utc_now()
            row["reused_existing_outputs"] = reused
            row["validated_outputs"] = validated_outputs or []
            row["validation_passed"] = error is None
            if error:
                row["error"] = error
                self.payload["failed_jobs"] += 1
            else:
                self.payload["completed_jobs"] += 1
            self.write()

    def close(self, state: str) -> None:
        with self.lock:
            self.payload["state"] = state
            self.payload["finished_at"] = _utc_now()
            self.write()


def _gpu_memory_used(gpu: int) -> int:
    result = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}",
        "--query-gpu=memory.used", "--format=csv,noheader,nounits",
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


def _validate_npz(path: Path) -> None:
    with np.load(path, allow_pickle=False) as payload:
        if not payload.files:
            raise ValueError(f"empty NPZ artifact: {path}")
        for name in payload.files:
            values = np.asarray(payload[name])
            if values.size == 0:
                raise ValueError(f"empty array {name} in {path}")
            if np.issubdtype(values.dtype, np.floating) and not np.isfinite(values).all():
                raise ValueError(f"non-finite array {name} in {path}")


def _expected_test_origins(config_path: str) -> np.ndarray:
    config = load_config(REPO / config_path)
    data = load_prepared_data(REPO / config["data"]["prepared_path"])
    history = int(config["model"]["history_steps"])
    horizon = int(config["model"]["horizon_steps"])
    count = len(data.values) - history - horizon + 1
    _, _, test = chronological_splits(
        count, train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=horizon,
    )
    return np.arange(test.start, test.stop, dtype=np.int64)


def _dump_evidence(job: Job) -> dict[str, object]:
    from scripts.hpo_study import validate_flow_metrics_payload
    from scripts.train_mars_flow import validate_head_artifacts

    prefix = job.command[job.command.index("--output-prefix") + 1]
    system = "hangzhou" if "hangzhou" in str(job.config) else "shanghai"
    tier = "gru" if "gru" in prefix else "agcrn"
    expected_origins = _expected_test_origins(str(job.config))
    training_config = load_config(REPO / str(job.config))["training"]
    evidence: dict[str, object] = {}
    for seed in job.seeds:
        relative = f"outputs/round1/preds/{job.arm}/{prefix}_seed{seed}.npz"
        with np.load(REPO / relative, allow_pickle=False) as payload:
            origins = np.asarray(payload["origins"], dtype=np.int64)
            prediction = np.asarray(payload["prediction"])
            target = np.asarray(payload["target"])
        if not np.array_equal(origins, expected_origins):
            raise ValueError(f"actual dump origins mismatch: {relative}")
        actual_metrics = validate_flow_metrics_payload(flow_metrics(prediction, target))
        metrics_path = REPO / f"outputs/round1/metrics/{job.arm}/{prefix}_seed{seed}.json"
        training_metrics = _load_json(metrics_path)
        reference = float(training_metrics["test_metrics"]["station_score"])
        delta = abs(float(actual_metrics["station_score"]) - reference)
        if delta >= 1e-3:
            raise ValueError(f"actual dump/training metric parity mismatch: {relative}")
        variant = "no_od" if job.arm == "no_od" else "base"
        validate_head_artifacts(
            REPO / f"outputs/round1/checkpoints/{job.arm}/{prefix}_seed{seed}.pt",
            metrics_path, seed=seed, variant=variant,
            residual_bound=7.5 if job.arm == "no_od" else 15.0,
            hidden_dim=128,
            learning_rate=float(training_config["learning_rate"]),
            validation_only=False,
            backbone_checkpoint_path=REPO / _backbone(tier, system, seed),
        )
        evidence[str(seed)] = {
            "seed": seed, "variant": variant,
            "origins_sha256": hashlib.sha256(origins.tobytes()).hexdigest(),
            "window_count": len(origins), "metric_absolute_delta": delta,
        }
    return evidence


def _job_variant(job: Job) -> str:
    if job.name.startswith("train_") or job.name.startswith("dump_"):
        return "no_od" if job.arm == "no_od" else "base"
    if job.arm == "hpo_validation_only":
        return "validation_only"
    return job.arm


def write_job_provenance(
    job: Job, audit: dict[str, object], *, backfilled: bool = False
) -> None:
    write_provenance(
        REPO, job=job.name, variant=_job_variant(job), seeds=job.seeds,
        config=str(job.config), inputs=job.inputs, outputs=job.outputs,
        origins_parity=audit, backfilled=backfilled,
        verification_method=(
            "backfill after independent checkpoint/metrics/backbone validation"
            if backfilled else
            "fresh job followed by content, schema, origins, parity, and input/output hash validation"
        ),
    )


def validate_job_outputs(
    job: Job, *, require_provenance: bool = True
) -> dict[str, object]:
    """Return required outputs only after complete job-specific validation."""
    from scripts.train_mars_flow import validate_head_artifacts

    audit: dict[str, object] = {}
    if job.arm == "hpo_validation_only":
        from scripts.hpo_study import (
            validate_final_evaluation,
            validate_selection_artifacts,
        )
        smoke = job.name.startswith("smoke_")
        taus = [10.0] if smoke else [5.0, 7.5, 10.0]
        selection_path = REPO / job.outputs[0]
        selection, selection_sha256 = validate_selection_artifacts(
            REPO, selection_path, taus=taus, seeds=job.seeds,
            width=128, lr=0.001,
        )
        audit = {
            "selection_sha256": selection_sha256,
            "candidate_count": len(selection["runs"]), "final_metrics": {},
        }
        final_paths = validate_final_evaluation(
            REPO, selection_path,
            REPO / ("outputs/round1/smoke/batch2/hpo_final.json" if smoke else
                    "outputs/round1/json/hpo_validation_only_final_test.json"),
            REPO / ("outputs/round1/smoke/batch2/hpo_metrics" if smoke else
                    "outputs/round1/metrics/hpo_validation_only"),
            taus=taus, seeds=job.seeds, width=128, lr=0.001,
        )
        for path in final_paths:
            relative = str(path.relative_to(REPO))
            if relative not in job.outputs:
                job.outputs.append(relative)
            raw = path.with_name(path.name.replace(".json", ".raw.json"))
            raw_relative = str(raw.relative_to(REPO))
            if raw_relative not in job.inputs:
                job.inputs.append(raw_relative)
            audit["final_metrics"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()

    if job.name.startswith("train_"):
        checkpoint = next(Path(value) for value in job.outputs if value.endswith(".pt"))
        metrics = next(Path(value) for value in job.outputs if value.endswith(".json"))
        training = load_config(REPO / str(job.config))["training"]
        validate_head_artifacts(
            REPO / checkpoint, REPO / metrics, seed=job.seeds[0],
            variant="no_od" if job.arm == "no_od" else "base",
            residual_bound=7.5 if job.arm == "no_od" else 15.0,
            hidden_dim=128, learning_rate=float(training["learning_rate"]),
            validation_only=False,
            backbone_checkpoint_path=REPO / job.inputs[1],
        )
        audit = {
            "checkpoint_reload": True, "summary_metrics_match": True,
            "backbone_tensor_identity": True, "origins": "not_applicable_training",
        }

    for relative in job.outputs:
        path = REPO / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing/empty required output: {relative}")
        if path.suffix == ".json":
            payload = _load_json(path)
            _assert_finite(payload)
        elif path.suffix == ".npz":
            _validate_npz(path)

    if job.name.startswith("dump_"):
        report = _load_json(REPO / next(
            value for value in job.outputs if value.endswith("_dump_report.json")
        ))
        config = load_config(REPO / str(job.config))
        if (
            report.get("config") != job.config
            or report.get("data_batch_size") != config["data"]["batch_size"]
            or report.get("seeds") != job.seeds
        ):
            raise ValueError(f"dump provenance mismatch: {job.name}")
        for relative in job.outputs:
            if not relative.endswith(".npz"):
                continue
            with np.load(REPO / relative, allow_pickle=False) as payload:
                if not {"prediction", "backbone", "correction", "target", "origins"} <= set(payload.files):
                    raise ValueError(f"dump arrays incomplete: {relative}")
                windows = len(payload["origins"])
                if windows == 0 or any(len(payload[name]) != windows for name in (
                    "prediction", "backbone", "correction", "target"
                )):
                    raise ValueError(f"dump window mismatch: {relative}")
        audit = {"dumps": _dump_evidence(job)}

    if "analysis_fixed15" in job.name:
        report = _load_json(REPO / job.outputs[0])
        config = load_config(REPO / str(job.config))
        protocol = report.get("protocol", {})
        if (
            report.get("comparison") != "fixed_tau15_vs_learned_2tau_envelope"
            or report.get("seeds") != job.seeds
            or protocol.get("config") != job.config
            or protocol.get("data_batch_size") != config["data"]["batch_size"]
            or protocol.get("fixed_dump_and_learned_analysis_use_same_config") is not True
        ):
            raise ValueError(f"fixed15 analysis provenance mismatch: {job.name}")
        variants_start = job.command.index("--variants") + 1
        variants_end = job.command.index("--replicates")
        expected_variants = job.command[variants_start:variants_end]
        if set(report.get("variants", {})) != set(expected_variants):
            raise ValueError(f"fixed15 analysis variant schema mismatch: {job.name}")
        dump = dump_job(
            "fixed15", "gru" if "gru" in job.name else "agcrn",
            str(report.get("system")), job.seeds,
        )
        actual_dump = _dump_evidence(dump)
        for seed in job.seeds:
            alignment = report.get("alignment", {}).get(str(seed), {})
            actual = actual_dump[str(seed)]
            if (
                alignment.get("origins_match_expected_test_split") is not True
                or alignment.get("learned_window_count_matches") is not True
                or alignment.get("config") != job.config
                or alignment.get("data_batch_size") != config["data"]["batch_size"]
                or alignment.get("origins_sha256") != actual["origins_sha256"]
                or alignment.get("window_count") != actual["window_count"]
                or not math.isclose(
                    float(alignment.get("metric_absolute_delta", np.inf)),
                    float(actual["metric_absolute_delta"]),
                    rel_tol=0.0, abs_tol=1e-12,
                )
            ):
                raise ValueError(f"fixed15 analysis actual alignment/parity mismatch: seed {seed}")
        for variant in expected_variants:
            per_seed = report["variants"][variant].get("per_seed", {})
            if set(per_seed) != {str(seed) for seed in job.seeds}:
                raise ValueError(f"fixed15 analysis seed schema mismatch: {variant}")
        audit = {
            "fixed_dump": actual_dump,
            "variant_seed_schema": {variant: job.seeds for variant in expected_variants},
        }
    elif job.name == "analysis_no_od":
        report = _load_json(REPO / job.outputs[0])
        if report.get("seeds") != job.seeds:
            raise ValueError("no-OD analysis seed mismatch")
        dump = dump_job("no_od", "agcrn", "shanghai", job.seeds)
        actual_dump = _dump_evidence(dump)
        base_origins: dict[str, bool] = {}
        static_zero: dict[str, bool] = {}
        for seed in job.seeds:
            audit_row = report.get("zero_od_audit", {}).get(str(seed), {})
            if not audit_row.get("static_od_zero") or not audit_row.get("context_od_zero"):
                raise ValueError(f"no-OD analysis audit missing seed {seed}")
            with np.load(
                REPO / f"outputs/preds/agcrn_shanghai_seed{seed}.npz", allow_pickle=False
            ) as base_dump:
                base = np.asarray(base_dump["origins"], dtype=np.int64)
            expected = _expected_test_origins("configs/agcrn_shanghai.yaml")
            base_origins[str(seed)] = bool(np.array_equal(base, expected))
            if not base_origins[str(seed)]:
                raise ValueError(f"no-OD/base actual origins mismatch for seed {seed}")
            checkpoint = torch.load(
                REPO / f"outputs/round1/checkpoints/no_od/no_od_agcrn_shanghai_seed{seed}.pt",
                map_location="cpu",
            )
            static_zero[str(seed)] = bool(
                torch.count_nonzero(checkpoint["station_features"][:, 4:7]) == 0
            )
            if not static_zero[str(seed)]:
                raise ValueError(f"no-OD actual static OD is nonzero for seed {seed}")
        audit = {
            "no_od_dump": actual_dump, "base_origins_match": base_origins,
            "static_od_zero": static_zero,
        }

    if job.arm == "controls_independent_tuning":
        report = _load_json(REPO / next(
            value for value in job.outputs if value.endswith(".json")
        ))
        if report.get("seeds") != job.seeds:
            raise ValueError(f"controls seed mismatch: {job.name}")
        for seed in job.seeds:
            tuning = report.get("tuning", {}).get(str(seed), {})
            if not {"ridge", "bounded_ridge", "same_context_ridge", "lasso"} <= set(tuning):
                raise ValueError(f"controls tuning incomplete: seed {seed}")
            if not tuning["lasso"].get("all_candidates_converged"):
                raise ValueError(f"controls Lasso convergence failure: seed {seed}")
        audit = {"seeds": job.seeds, "controls_schema_complete": True}
    if require_provenance:
        validate_provenance(
            REPO, job=job.name, variant=_job_variant(job), seeds=job.seeds,
            config=str(job.config), inputs=job.inputs, outputs=job.outputs,
            origins_parity=audit,
        )
    return {"outputs": list(job.outputs), "audit": audit}


def _execute_job(job: Job, state: QueueState, device: str, *, gpu: int | None = None) -> None:
    try:
        evidence = validate_job_outputs(job)
    except Exception as exc:
        print(f"INVALID/INCOMPLETE {job.name}: {exc}; executing job", flush=True)
    else:
        print(f"REUSE {job.name}: complete artifacts validated", flush=True)
        state.start(job, device)
        state.finish(job, reused=True, validated_outputs=evidence["outputs"])
        return
    if gpu is not None:
        _wait_for_gpu(gpu, job.name)
    state.start(job, device)
    log_path = REPO / job.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "6"
    env["MKL_NUM_THREADS"] = "6"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n=== {_utc_now()} {job.name} device={device} ===\n")
            handle.flush()
            subprocess.run(
                job.command, cwd=REPO, env=env, check=True,
                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
            )
        evidence = validate_job_outputs(job, require_provenance=False)
        write_job_provenance(job, evidence["audit"])
        evidence = validate_job_outputs(job)
        state.finish(job, validated_outputs=evidence["outputs"])
        print(f"DONE {job.name}: complete artifacts validated", flush=True)
    except Exception as exc:
        state.finish(job, error=f"{type(exc).__name__}: {exc}")
        print(f"FAILED {job.name}: {exc}", flush=True)
        raise


def _run_gpu_jobs(jobs: list[Job], state: QueueState) -> None:
    available: queue.Queue[int] = queue.Queue()
    for gpu in range(4):
        available.put(gpu)

    def run(job: Job) -> None:
        gpu = available.get()
        try:
            _execute_job(job, state, f"cuda:{gpu}", gpu=gpu)
        finally:
            available.put(gpu)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(run, job) for job in jobs]
        errors = []
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError(f"GPU phase had {len(errors)} failed jobs: {errors}")


def _run_cpu_jobs(jobs: list[Job], state: QueueState) -> None:
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as executor:
        futures = [executor.submit(_execute_job, job, state, "cpu") for job in jobs]
        for future in futures:
            future.result()


def _assert_finite(payload: object, path: str = "$") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            _assert_finite(value, f"{path}.{key}")
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _assert_finite(value, f"{path}[{index}]")
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise ValueError(f"non-finite number at {path}")


def _reload_checkpoint(relative: str) -> tuple[dict, object]:
    from mars_flow.backbone import build_backbone
    from mars_flow.model import MARSFlow, MARSFlowConfig

    checkpoint = torch.load(REPO / relative, map_location="cpu")
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], torch.device("cpu")
    )
    model = MARSFlow(
        MARSFlowConfig(**checkpoint["model_config"]), backbone,
        checkpoint["station_features"].numpy(),
    )
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint, model


def validate_smoke() -> dict[str, object]:
    from mars_flow.data import load_prepared_data
    from mars_flow.features import build_context_features
    from mars_flow.model import MARSFlowConfig
    from scripts.hpo_study import assert_no_test_fields

    checks: dict[str, object] = {}
    fixed_ckpt = "outputs/round1/checkpoints/fixed15/fixed15_agcrn_shanghai_seed1.pt"
    fixed_metrics = "outputs/round1/metrics/fixed15/fixed15_agcrn_shanghai_seed1.json"
    fixed, fixed_model = _reload_checkpoint(fixed_ckpt)
    metrics = _load_json(REPO / fixed_metrics)
    _assert_finite(metrics)
    assert fixed["model_config"]["residual_bound"] == 15.0
    assert fixed["model_config"]["bound_scope"] == "global"
    assert torch.all(fixed_model.current_bound() == 15.0)
    checks["fixed15"] = {
        "checkpoint_reloaded": True, "metrics_finite": True,
        "residual_bound": 15.0, "bound_scope": "global",
        "checkpoint": fixed_ckpt, "metrics": fixed_metrics,
    }

    no_od_ckpt = "outputs/round1/checkpoints/no_od/no_od_agcrn_shanghai_seed1.pt"
    no_od_metrics = "outputs/round1/metrics/no_od/no_od_agcrn_shanghai_seed1.json"
    no_od, no_od_model = _reload_checkpoint(no_od_ckpt)
    no_od_summary = _load_json(REPO / no_od_metrics)
    _assert_finite(no_od_summary)
    station = no_od["station_features"].numpy()
    assert np.count_nonzero(station[:, 4:7]) == 0
    assert no_od["summary"]["variant"] == "no_od"
    assert no_od["summary"]["zero_od"] is True
    base = torch.load(REPO / "checkpoints/mars_flow_agcrn_shanghai_seed1.pt", map_location="cpu")
    np.testing.assert_array_equal(station[:, :4], base["station_features"].numpy()[:, :4])
    data = load_prepared_data(REPO / "data/metroflow.npz")
    model_config = MARSFlowConfig(**no_od["model_config"])
    count = model_config.history_steps + model_config.horizon_steps + 1
    reliability = {name: value.numpy() for name, value in no_od["reliability"].items()}
    context = build_context_features(
        values=data.values[:count], time_keys=data.time_keys[:count],
        station_features=station,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps, reliability=reliability,
    )
    assert np.count_nonzero(context[..., 9:12]) == 0
    assert no_od_model.config.residual_bound == 7.5
    checks["no_od"] = {
        "checkpoint_reloaded": True, "metrics_finite": True,
        "static_od_zero": True, "context_od_zero": True,
        "profile_channels_match_base": True,
        "checkpoint": no_od_ckpt, "metrics": no_od_metrics,
    }

    selection_path = REPO / "outputs/round1/smoke/batch2/hpo_selection.json"
    selection = _load_json(selection_path)
    assert_no_test_fields(selection)
    assert len(selection["runs"]) == 1
    candidate = selection["runs"][0]
    candidate_metrics = _load_json(REPO / candidate["metrics"])
    assert_no_test_fields(candidate_metrics)
    candidate_checkpoint, _ = _reload_checkpoint(candidate["checkpoint"])
    assert_no_test_fields(candidate_checkpoint["summary"])
    _assert_finite(selection)
    checks["hpo_validation_only"] = {
        "checkpoint_reloaded": True, "selection_has_no_test_fields": True,
        "candidate_metrics_have_no_test_fields": True,
        "candidate_checkpoint_has_no_test_fields": True,
        "candidate_count": 1, "selection": str(selection_path.relative_to(REPO)),
    }

    controls_path = REPO / "outputs/round1/smoke/batch2/controls_shanghai.json"
    controls = _load_json(controls_path)
    _assert_finite(controls)
    tuning = controls["tuning"]["1"]
    assert set(tuning) == {"ridge", "bounded_ridge", "same_context_ridge", "lasso"}
    for name in ("ridge", "bounded_ridge", "same_context_ridge"):
        row = tuning[name]
        assert row["grid"] == [0.1, 1.0, 10.0, 100.0]
        assert len(row["candidates"]) == len(row["grid"])
        assert row["selected_lambda"] in row["grid"]
        assert all("validation_station_score" in candidate for candidate in row["candidates"])
    lasso = tuning["lasso"]
    assert lasso["all_candidates_converged"] is True
    assert all(
        candidate["nonconverged_unit_count"] == 0
        for candidate in lasso["candidates"]
    )
    checks["controls_independent_tuning"] = {
        "system": "shanghai", "seed": 1, "metrics_finite": True,
        "independent_tuning_records": [
            "ridge", "bounded_ridge", "same_context_ridge"
        ],
        "lasso_all_candidates_converged": True,
        "lasso_selected_alpha": lasso["selected_alpha"],
        "lasso_protocol": "per-unit training feature standardization; max_iter=50000; tol=1e-6",
        "output": str(controls_path.relative_to(REPO)),
    }
    return {"all_passed": True, "finished_at": _utc_now(), "checks": checks}


def run_smoke() -> None:
    jobs = [
        training_job("fixed15", "agcrn", "shanghai", 1),
        training_job("no_od", "agcrn", "shanghai", 1),
        hpo_job(smoke=True),
        controls_job("shanghai", smoke=True),
    ]
    state = QueueState(len(jobs))
    try:
        for gpu in range(4):
            print(f"GPU {gpu}: {_gpu_memory_used(gpu)} MiB used before smoke", flush=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = []
            for gpu, job in enumerate(jobs[:3]):
                futures.append(executor.submit(_execute_job, job, state, f"cuda:{gpu}", gpu=gpu))
            futures.append(executor.submit(_execute_job, jobs[3], state, "cpu"))
            for future in futures:
                future.result()
        smoke = validate_smoke()
        _save_json(REPO / SMOKE_PATH, smoke)
        state.close("completed")
        print(f"SMOKE PASSED: {SMOKE_PATH}", flush=True)
    except Exception as exc:
        _save_json(REPO / SMOKE_PATH, {
            "all_passed": False, "finished_at": _utc_now(),
            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
        })
        state.close("failed")
        raise


def run_weak_smoke() -> None:
    jobs = [
        job for system in ("shanghai", "hangzhou")
        for job in (dump_job("fixed15", "gru", system, [2]), weak_analysis_smoke_job(system))
    ]
    state = QueueState(len(jobs))
    try:
        reports = {}
        for system in ("shanghai", "hangzhou"):
            dump = dump_job("fixed15", "gru", system, [2])
            analysis = weak_analysis_smoke_job(system)
            _execute_job(dump, state, "cuda:0", gpu=0)
            _execute_job(analysis, state, "cuda:0", gpu=0)
            report = _load_json(REPO / analysis.outputs[0])
            reports[system] = {
                "path": analysis.outputs[0],
                "config": report["protocol"]["config"],
                "data_batch_size": report["protocol"]["data_batch_size"],
                "alignment": report["alignment"]["2"],
            }
        result = {"all_passed": True, "finished_at": _utc_now(), "systems": reports}
        _save_json(REPO / "outputs/round1/smoke/batch2/weak_paired_smoke.json", result)
        smoke = _load_json(REPO / SMOKE_PATH)
        smoke["checks"]["weak_paired_analysis"] = result
        smoke["all_passed"] = True
        _save_json(REPO / SMOKE_PATH, smoke)
        state.close("completed")
        print("WEAK PAIRED SMOKE PASSED", flush=True)
    except Exception as exc:
        state.close("failed")
        _save_json(REPO / "outputs/round1/smoke/batch2/weak_paired_smoke.json", {
            "all_passed": False, "error": str(exc), "traceback": traceback.format_exc(),
        })
        smoke = _load_json(REPO / SMOKE_PATH)
        smoke["all_passed"] = False
        _save_json(REPO / SMOKE_PATH, smoke)
        raise


def run_hpo_smoke() -> None:
    job = hpo_job(smoke=True)
    state = QueueState(1)
    try:
        _execute_job(job, state, "cuda:0", gpu=0)
        report = _load_json(REPO / "outputs/round1/smoke/batch2/hpo_final.json")
        result = {
            "all_passed": True, "finished_at": _utc_now(),
            "selection": job.outputs[0],
            "final_report": "outputs/round1/smoke/batch2/hpo_final.json",
            "final_metrics": [
                value for value in job.outputs if "/final_tau" in value
            ],
            "seeds": [row["seed"] for row in report["runs"]],
        }
        _save_json(REPO / "outputs/round1/smoke/batch2/hpo_smoke.json", result)
        smoke = _load_json(REPO / SMOKE_PATH)
        smoke["checks"]["hpo_content_provenance_smoke"] = result
        smoke["all_passed"] = bool(
            smoke.get("checks", {}).get("weak_paired_analysis", {}).get("all_passed")
        )
        _save_json(REPO / SMOKE_PATH, smoke)
        state.close("completed")
        print("HPO CONTENT/FINAL SMOKE PASSED", flush=True)
    except Exception as exc:
        state.close("failed")
        smoke = _load_json(REPO / SMOKE_PATH)
        smoke["all_passed"] = False
        _save_json(REPO / SMOKE_PATH, smoke)
        _save_json(REPO / "outputs/round1/smoke/batch2/hpo_smoke.json", {
            "all_passed": False, "error": str(exc), "traceback": traceback.format_exc(),
        })
        raise


def _code_diff_hash() -> dict[str, object]:
    tracked = subprocess.check_output(
        ["git", "diff", "--", "code/MARS-Flow"], cwd=WORKTREE
    )
    digest = hashlib.sha256(tracked)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "code/MARS-Flow"],
        cwd=WORKTREE, text=True,
    ).splitlines()
    source_rows = []
    for relative in sorted(untracked):
        if not relative.endswith(".py"):
            continue
        content = (WORKTREE / relative).read_bytes()
        digest.update(relative.encode() + b"\0" + content)
        source_rows.append({"path": relative, "sha256": hashlib.sha256(content).hexdigest()})
    return {
        "algorithm": "sha256(tracked git diff plus untracked Python path/content)",
        "combined_sha256": digest.hexdigest(),
        "untracked_python": source_rows,
    }


def _git_status() -> str:
    return subprocess.check_output(
        ["git", "status", "--short"], cwd=WORKTREE, text=True
    )


def _hpo_candidate_matrix() -> list[dict[str, object]]:
    rows = []
    for tau in (5.0, 7.5, 10.0):
        for seed in (1, 2, 3):
            tag = f"tau{tau:g}_seed{seed}"
            checkpoint = f"outputs/round1/checkpoints/hpo_validation_only/candidate_{tag}.pt"
            metrics = f"outputs/round1/metrics/hpo_validation_only/metrics_{tag}.json"
            rows.append({
                "tau": tau, "seed": seed, "hidden_dim": 128, "learning_rate": 0.001,
                "config": "configs/agcrn_shanghai.yaml",
                "command": [
                    sys.executable, "train.py", "--config", "configs/agcrn_shanghai.yaml",
                    "--seed", str(seed), "--variant", "base", "--hidden-dim", "128",
                    "--learning-rate", "0.001", "--residual-bound", str(tau),
                    "--backbone-checkpoint", f"checkpoints/agcrn_shanghai_seed{seed}.pt",
                    "--checkpoint", checkpoint, "--metrics", metrics,
                    "--od-cache", "outputs/round1/cache/od_prior_metroflow.npz",
                    "--validation-only",
                ],
                "outputs": [checkpoint, metrics],
            })
    return rows


def _write_manifest(state: str, *, error: str | None = None) -> None:
    phases = build_formal_phases()
    jobs = [job for _, phase_jobs, _ in phases for job in phase_jobs]
    smoke = _load_json(REPO / SMOKE_PATH)
    previous = _load_json(REPO / MANIFEST_PATH) if (REPO / MANIFEST_PATH).exists() else {}
    same_process = previous.get("queue_pid") == os.getpid()
    for _, phase_jobs, _ in phases:
        for job in phase_jobs:
            selection = REPO / "outputs/round1/json/hpo_validation_only.json"
            if job.name == "hpo_validation_only" and selection.exists():
                from scripts.hpo_study import required_final_metrics
                selected = _load_json(selection)
                for path in required_final_metrics(
                    selected, REPO / "outputs/round1/metrics/hpo_validation_only"
                ):
                    relative = str(path.relative_to(REPO))
                    if relative not in job.outputs:
                        job.outputs.append(relative)
    payload: dict[str, object] = {
        "status": state,
        "queue_pid": os.getpid(),
        "started_at": previous.get("started_at", _utc_now()) if same_process else _utc_now(),
        "finished_at": None if state == "running" else _utc_now(),
        "job_matrix": [
            {"phase": phase_name, "resource": resource, **job.manifest_row()}
            for phase_name, phase_jobs, resource in phases
            for job in phase_jobs
        ],
        "hpo_candidate_matrix": _hpo_candidate_matrix(),
        "hpo_post_selection_protocol": {
            "selection_prerequisite": "outputs/round1/json/hpo_validation_only.json",
            "command_template": [
                sys.executable, "scripts/evaluate.py",
                "--config", "configs/agcrn_shanghai.yaml",
                "--checkpoint", "<selected candidate checkpoint>",
                "--output", "outputs/round1/metrics/hpo_validation_only/final_tau<selected>_seed<seed>.json",
            ],
            "evaluations": "once for each selected-candidate seed",
            "report": "outputs/round1/json/hpo_validation_only_final_test.json",
        },
        "counts": {
            "top_level_jobs": len(jobs),
            "head_training_runs": 28,
            "fixed15_runs": 14, "no_od_runs": 5, "hpo_candidate_runs": 9,
            "controls_systems": 2,
        },
        "smoke": {
            "path": str(SMOKE_PATH), "all_passed": smoke["all_passed"], "checks": smoke.get("checks", {}),
        },
        "smoke_reuse": {
            "fixed15": "formal seed-1 checkpoint and metrics reused",
            "no_od": "formal seed-1 checkpoint and metrics reused",
            "hpo": "tau=10 seed-1 validation-only candidate reused; formal selection includes all nine candidates",
            "controls": "not reused: smoke used one seed and 32 bootstrap replicates; formal uses all seeds and 10000",
        },
        "git": {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip(),
            "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=WORKTREE, text=True).strip(),
            "code_diff": _code_diff_hash(),
            "status_at_launch": _git_status(),
        },
        "status_file": str(STATUS_PATH), "queue_log": str(QUEUE_LOG),
        "gpu_preflight_mib": [_gpu_memory_used(gpu) for gpu in range(4)],
        "historical_outputs_modified": False,
        "resume_policy": "reuse only artifacts passing schema, finite-value, checkpoint-load, provenance, and HPO hash-binding validation",
    }
    resume_validation = REPO / "outputs/round1/logs/batch2/resume_validation.json"
    if resume_validation.exists():
        payload["resume_validation"] = _load_json(resume_validation)
    if previous and not same_process:
        payload["previous_run"] = {
            "queue_pid": previous.get("queue_pid"),
            "status": previous.get("status"),
            "pause_reason": previous.get("pause_reason"),
            "code_diff_sha256": previous.get("git", {}).get("code_diff", {}).get("combined_sha256"),
            "archive": previous.get("archive"),
        }
    if error:
        payload["error"] = error
    _save_json(REPO / MANIFEST_PATH, payload)


def run_formal() -> None:
    previous_manifest = (
        _load_json(REPO / MANIFEST_PATH) if (REPO / MANIFEST_PATH).exists() else {}
    )
    smoke = _load_json(REPO / SMOKE_PATH)
    if (
        not smoke.get("all_passed")
        or not smoke.get("checks", {}).get("weak_paired_analysis", {}).get("all_passed")
        or not smoke.get("checks", {}).get("hpo_content_provenance_smoke", {}).get("all_passed")
    ):
        raise RuntimeError("formal queue requires all-passed Batch-2, weak-paired, and HPO-final smokes")
    phases = build_formal_phases()
    total = sum(len(jobs) for _, jobs, _ in phases)
    state = QueueState(total)
    if previous_manifest:
        state.payload["resume_from"] = {
            "pid": previous_manifest.get("queue_pid"),
            "status": previous_manifest.get("status"),
            "pause_reason": previous_manifest.get("pause_reason"),
            "archive": previous_manifest.get("archive"),
        }
        state.write()
    _write_manifest("running")
    try:
        for phase_name, jobs, resource in phases:
            print(f"PHASE {phase_name}: {len(jobs)} {resource} jobs", flush=True)
            if resource == "gpu":
                _run_gpu_jobs(jobs, state)
            else:
                _run_cpu_jobs(jobs, state)
        # A successful subprocess is insufficient: every required artifact,
        # including dynamically selected HPO per-seed finals, must revalidate.
        for _, jobs, _ in phases:
            for job in jobs:
                validate_job_outputs(job)
        state.close("completed")
        _write_manifest("completed")
        print("BATCH2 QUEUE COMPLETED", flush=True)
    except Exception as exc:
        state.close("failed")
        _write_manifest("failed", error=f"{type(exc).__name__}: {exc}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "weak-smoke", "hpo-smoke", "run"])
    args = parser.parse_args()
    if args.mode == "smoke":
        run_smoke()
    elif args.mode == "weak-smoke":
        run_weak_smoke()
    elif args.mode == "hpo-smoke":
        run_hpo_smoke()
    else:
        run_formal()


if __name__ == "__main__":
    main()
