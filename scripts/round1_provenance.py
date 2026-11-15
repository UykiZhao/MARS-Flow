"""Content-addressed provenance for resumable Round-1 experiment artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from mars_flow.data import (
    chronological_splits,
    load_prepared_data,
    training_observation_stop,
)
from mars_flow.utils import load_config, save_json

SCHEMA_VERSION = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_diff_sha256(repo: Path) -> str:
    worktree = repo.parents[1]
    tracked = subprocess.check_output(
        ["git", "diff", "--", "code/MARS-Flow"], cwd=worktree
    )
    digest = hashlib.sha256(tracked)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "code/MARS-Flow"],
        cwd=worktree, text=True,
    ).splitlines()
    for relative in sorted(untracked):
        if relative.endswith(".py"):
            content = (worktree / relative).read_bytes()
            digest.update(relative.encode() + b"\0" + content)
    return digest.hexdigest()


def actual_od_cache_input(repo: Path, config_path: str, explicit_cache: Path) -> str:
    """Resolve the cache exactly as training does, including stale fallback."""
    config = load_config(repo / config_path)
    data = load_prepared_data(repo / config["data"]["prepared_path"])
    history = int(config["model"]["history_steps"])
    horizon = int(config["model"]["horizon_steps"])
    count = len(data.values) - history - horizon + 1
    train, _, _ = chronological_splits(
        count, train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=horizon,
    )
    stop = training_observation_stop(
        train, history_steps=history, horizon_steps=horizon,
        observation_count=len(data.values),
    )
    stem = Path(config["data"]["prepared_path"]).stem
    legacy = repo / f"outputs/cache_od_prior_{stem}.npz"
    for candidate in (explicit_cache, legacy):
        if not candidate.exists():
            continue
        with np.load(candidate, allow_pickle=False) as payload:
            if int(payload["training_stop"]) == int(stop):
                return str(candidate.relative_to(repo))
    return str(explicit_cache.relative_to(repo))


def provenance_path(repo: Path, job_name: str) -> Path:
    return repo / "outputs/round1/provenance" / f"{job_name}.json"


def _hashes(repo: Path, paths: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in paths:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"provenance paths must be repository-relative: {relative}")
        full = repo / path
        if not full.is_file():
            raise ValueError(f"provenance input/output is not a file: {relative}")
        result[str(path)] = file_sha256(full)
    if len(result) != len(paths):
        raise ValueError("duplicate provenance paths are not allowed")
    return result


def write_provenance(
    repo: Path,
    *,
    job: str,
    variant: str,
    seeds: list[int],
    config: str,
    inputs: list[str],
    outputs: list[str],
    origins_parity: dict[str, object],
    backfilled: bool = False,
    verification_method: str,
) -> Path:
    now = datetime.now(timezone.utc).isoformat()
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "job": job,
        "variant": variant,
        "seeds": seeds,
        "config": config,
        "config_sha256": file_sha256(repo / config),
        "inputs": _hashes(repo, inputs),
        "outputs": _hashes(repo, outputs),
        "origins_parity": origins_parity,
        "code_diff_sha256": code_diff_sha256(repo),
        "created_at": now,
        "verification_method": verification_method,
    }
    if backfilled:
        payload["backfilled_at"] = now
        payload["backfill_policy"] = (
            "content hashes added only after independent artifact reload, "
            "summary/metrics consistency, and frozen-backbone identity validation"
        )
    path = provenance_path(repo, job)
    save_json(path, payload)
    return path


def _assert_finite(payload: object) -> None:
    if isinstance(payload, dict):
        for value in payload.values():
            _assert_finite(value)
    elif isinstance(payload, list):
        for value in payload:
            _assert_finite(value)
    elif isinstance(payload, float) and not math.isfinite(payload):
        raise ValueError("non-finite provenance number")


def validate_provenance(
    repo: Path,
    *,
    job: str,
    variant: str,
    seeds: list[int],
    config: str,
    inputs: list[str],
    outputs: list[str],
    origins_parity: dict[str, object],
) -> None:
    path = provenance_path(repo, job)
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"provenance must be a JSON object: {path}")
    _assert_finite(payload)
    expected_identity = {
        "schema_version": SCHEMA_VERSION, "job": job, "variant": variant,
        "seeds": seeds, "config": config,
    }
    for key, value in expected_identity.items():
        if payload.get(key) != value:
            raise ValueError(f"provenance {key} mismatch for {job}")
    expected_inputs = _hashes(repo, inputs)
    expected_outputs = _hashes(repo, outputs)
    if payload.get("inputs") != expected_inputs:
        raise ValueError(f"provenance input content hash mismatch for {job}")
    if payload.get("outputs") != expected_outputs:
        raise ValueError(f"provenance output content hash mismatch for {job}")
    if (
        payload.get("config_sha256") != file_sha256(repo / config)
        or expected_inputs.get(config) != payload.get("config_sha256")
    ):
        raise ValueError(f"provenance config content hash mismatch for {job}")
    if payload.get("code_diff_sha256") != code_diff_sha256(repo):
        raise ValueError(f"provenance code diff mismatch for {job}")
    if payload.get("origins_parity") != origins_parity:
        raise ValueError(f"provenance origins/parity evidence mismatch for {job}")
    if not payload.get("verification_method"):
        raise ValueError(f"provenance verification method missing for {job}")
