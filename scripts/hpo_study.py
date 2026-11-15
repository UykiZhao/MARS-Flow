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
from datetime import datetime, timezone
import json
import math
import numbers
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mars_flow.utils import resolve_path, save_json
from scripts.train_mars_flow import (
    _assert_finite_json,
    _file_sha256,
    validate_head_artifacts,
)
from scripts.round1_provenance import (
    actual_od_cache_input,
    provenance_path,
    validate_provenance,
    write_provenance,
)

GRID_WIDTHS = [64, 96, 128]
GRID_LRS = [3e-4, 5e-4, 1e-3]
INITIAL = (64, 5e-4)
TAU_REVIEW = [5.0, 10.0]
NEAR_TIE = 0.005
VALIDATION_TAUS = [5.0, 7.5, 10.0]
VALIDATION_SEEDS = [1, 2, 3]
VALIDATION_HIDDEN_DIM = 128
VALIDATION_LR = 1e-3
REQUIRED_FLOW_METRICS = (
    "mae", "rmse", "relative_l1", "entry_mae", "exit_mae", "station_score",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_no_test_fields(payload: object, path: str = "$") -> None:
    """Reject test-derived fields anywhere in a validation-only artifact."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if "test" in str(key).lower():
                raise ValueError(f"validation-only artifact contains {path}.{key}")
            assert_no_test_fields(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            assert_no_test_fields(value, f"{path}[{index}]")


def select_tau(bound_means: dict[float, float]) -> tuple[float, float]:
    """Return (near-tie selection, raw minimum) using validation means only."""
    if not bound_means:
        raise ValueError("at least one tau candidate is required")
    if not all(math.isfinite(value) for value in bound_means.values()):
        raise ValueError("validation means must be finite")
    best_tau = min(bound_means, key=bound_means.get)
    selected_tau = best_tau
    for tau, value in sorted(bound_means.items()):
        if tau < best_tau and value - bound_means[best_tau] <= NEAR_TIE:
            selected_tau = tau
    return selected_tau, best_tau


def _candidate_inputs(repo: Path, seed: int, od_cache: Path) -> list[str]:
    actual_cache = actual_od_cache_input(
        repo, "configs/agcrn_shanghai.yaml", od_cache
    )
    return [
        "configs/agcrn_shanghai.yaml", "data/metroflow.npz",
        f"checkpoints/agcrn_shanghai_seed{seed}.pt", actual_cache,
    ]


def _candidate_audit() -> dict[str, object]:
    return {
        "checkpoint_reload": True, "summary_metrics_match": True,
        "backbone_tensor_identity": True, "origins": "not_applicable_training",
    }


def validate_candidate_artifacts(
    repo: Path,
    *,
    seed: int,
    tau: float,
    width: int,
    lr: float,
    metrics_path: Path,
    checkpoint_path: Path,
    od_cache: Path,
    allow_backfill: bool,
) -> dict[str, str]:
    hashes = validate_head_artifacts(
        checkpoint_path, metrics_path, seed=seed, variant="base",
        residual_bound=tau, hidden_dim=width, learning_rate=lr,
        validation_only=True,
        backbone_checkpoint_path=repo / f"checkpoints/agcrn_shanghai_seed{seed}.pt",
    )
    tag = f"tau{tau:g}_seed{seed}"
    job = f"hpo_candidate_{tag}"
    inputs = _candidate_inputs(repo, seed, od_cache)
    outputs = [
        str(checkpoint_path.relative_to(repo)), str(metrics_path.relative_to(repo)),
    ]
    if provenance_path(repo, job).exists():
        validate_provenance(
            repo, job=job, variant="base", seeds=[seed],
            config="configs/agcrn_shanghai.yaml", inputs=inputs, outputs=outputs,
            origins_parity=_candidate_audit(),
        )
    elif allow_backfill:
        write_provenance(
            repo, job=job, variant="base", seeds=[seed],
            config="configs/agcrn_shanghai.yaml", inputs=inputs, outputs=outputs,
            origins_parity=_candidate_audit(), backfilled=True,
            verification_method="checkpoint reload + summary/metrics equality + backbone tensor identity",
        )
    else:
        raise ValueError(f"candidate provenance missing for {tag}")
    return hashes


def run_validation_candidate(
    repo: Path,
    *,
    seed: int,
    tau: float,
    width: int,
    lr: float,
    python: str,
    metrics_dir: Path,
    checkpoint_dir: Path,
    log_dir: Path,
    od_cache: Path,
) -> dict[str, object]:
    tag = f"tau{tau:g}_seed{seed}"
    metrics_path = metrics_dir / f"metrics_{tag}.json"
    checkpoint_path = checkpoint_dir / f"candidate_{tag}.pt"
    log_path = log_dir / f"candidate_{tag}.log"

    def validate(*, allow_backfill: bool = True) -> dict[str, str]:
        return validate_candidate_artifacts(
            repo, seed=seed, tau=tau, width=width, lr=lr,
            metrics_path=metrics_path, checkpoint_path=checkpoint_path,
            od_cache=od_cache, allow_backfill=allow_backfill,
        )

    try:
        hashes = validate()
        print(f"reuse validated HPO candidate {tag}", flush=True)
    except Exception as exc:
        print(f"invalid/incomplete HPO candidate {tag}: {exc}; retraining", flush=True)
        command = [
            python, "train.py",
            "--config", "configs/agcrn_shanghai.yaml",
            "--seed", str(seed),
            "--variant", "base",
            "--hidden-dim", str(width),
            "--learning-rate", str(lr),
            "--residual-bound", str(tau),
            "--backbone-checkpoint", f"checkpoints/agcrn_shanghai_seed{seed}.pt",
            "--checkpoint", str(checkpoint_path.relative_to(repo)),
            "--metrics", str(metrics_path.relative_to(repo)),
            "--od-cache", str(od_cache.relative_to(repo)),
            "--validation-only",
        ]
        with log_path.open("a") as handle:
            handle.write(f"\n=== {_utc_now()} validated-resume {tag} ===\n")
            handle.flush()
            subprocess.run(
                command, cwd=repo, check=True,
                stdout=handle, stderr=subprocess.STDOUT,
            )
        hashes = validate_head_artifacts(
            checkpoint_path, metrics_path, seed=seed, variant="base",
            residual_bound=tau, hidden_dim=width, learning_rate=lr,
            validation_only=True,
            backbone_checkpoint_path=repo / f"checkpoints/agcrn_shanghai_seed{seed}.pt",
        )
        job = f"hpo_candidate_{tag}"
        write_provenance(
            repo, job=job, variant="base", seeds=[seed],
            config="configs/agcrn_shanghai.yaml",
            inputs=_candidate_inputs(repo, seed, od_cache),
            outputs=[
                str(checkpoint_path.relative_to(repo)), str(metrics_path.relative_to(repo)),
            ],
            origins_parity=_candidate_audit(), backfilled=False,
            verification_method="fresh atomic training followed by checkpoint/metrics/backbone validation",
        )
        hashes = validate(allow_backfill=False)
    with metrics_path.open() as handle:
        metrics = json.load(handle)
    score = float(metrics["best_validation_metrics"]["station_score"])
    return {
        "seed": seed,
        "hidden_dim": width,
        "learning_rate": lr,
        "residual_bound": tau,
        "validation_station_score": score,
        "wall_seconds": metrics["timing"]["train_seconds"],
        "config": "configs/agcrn_shanghai.yaml",
        "checkpoint": str(checkpoint_path.relative_to(repo)),
        "metrics": str(metrics_path.relative_to(repo)),
        "log": str(log_path.relative_to(repo)),
        **hashes,
    }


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


def _load_json_object(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    _assert_finite_json(payload)
    return payload


def validate_selection_artifacts(
    repo: Path,
    selection_path: Path,
    *,
    taus: list[float],
    seeds: list[int],
    width: int,
    lr: float,
    od_cache: Path | None = None,
) -> tuple[dict[str, object], str]:
    selection = _load_json_object(selection_path)
    assert_no_test_fields(selection)
    protocol = selection["protocol"]
    if (
        selection.get("mode") != "validation_only"
        or protocol["taus"] != taus or protocol["seeds"] != seeds
        or int(protocol["hidden_dim"]) != width
        or float(protocol["learning_rate"]) != lr
        or int(protocol["run_count"]) != len(taus) * len(seeds)
    ):
        raise ValueError("HPO selection protocol mismatch")
    runs = selection["runs"]
    expected = {(float(tau), int(seed)) for tau in taus for seed in seeds}
    actual = {(float(row["residual_bound"]), int(row["seed"])) for row in runs}
    if len(runs) != len(expected) or actual != expected:
        raise ValueError("HPO selection candidate matrix mismatch")
    for row in runs:
        if row["config"] != "configs/agcrn_shanghai.yaml":
            raise ValueError("HPO candidate config mismatch")
        if int(row["hidden_dim"]) != width or float(row["learning_rate"]) != lr:
            raise ValueError("HPO candidate fixed hyperparameters mismatch")
        hashes = validate_candidate_artifacts(
            repo, seed=int(row["seed"]), tau=float(row["residual_bound"]),
            width=width, lr=lr,
            metrics_path=resolve_path(repo, row["metrics"]),
            checkpoint_path=resolve_path(repo, row["checkpoint"]),
            od_cache=od_cache or repo / "outputs/round1/cache/od_prior_metroflow.npz",
            allow_backfill=False,
        )
        if any(row[key] != value for key, value in hashes.items()):
            raise ValueError("HPO selection does not match current candidate artifacts")
    bound_means = {
        tau: float(sum(
            row["validation_station_score"] for row in runs
            if float(row["residual_bound"]) == tau
        ) / len(seeds))
        for tau in taus
    }
    selected_tau, raw_best = select_tau(bound_means)
    selected = selection["selected"]
    if (
        float(selected["residual_bound"]) != selected_tau
        or int(selected["hidden_dim"]) != width
        or float(selected["learning_rate"]) != lr
        or float(selection["raw_minimum_tau"]) != raw_best
        or selection["bound_means"] != {
            f"tau{tau:g}": value for tau, value in bound_means.items()
        }
    ):
        raise ValueError("HPO selection is not reproducible from validation runs")
    return selection, _file_sha256(selection_path)


def required_final_metrics(
    selection: dict[str, object], metrics_dir: Path
) -> list[Path]:
    selected_tau = float(selection["selected"]["residual_bound"])
    return [
        metrics_dir / f"final_tau{selected_tau:g}_seed{int(row['seed'])}.json"
        for row in selection["runs"]
        if float(row["residual_bound"]) == selected_tau
    ]


def validate_flow_metrics_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError("test_metrics must be a mapping")
    missing = set(REQUIRED_FLOW_METRICS) - set(payload)
    if missing:
        raise ValueError(f"test_metrics missing keys: {sorted(missing)}")
    for key in REQUIRED_FLOW_METRICS:
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"test_metrics.{key} must be a real number, not bool")
        if not math.isfinite(float(value)):
            raise ValueError(f"test_metrics.{key} must be finite")
    expected_score = 0.5 * (float(payload["entry_mae"]) + float(payload["exit_mae"]))
    if not math.isclose(
        float(payload["station_score"]), expected_score,
        rel_tol=1e-6, abs_tol=1e-6,
    ):
        raise ValueError("test_metrics.station_score is inconsistent with entry/exit MAE")
    return payload


def _validate_final_metrics(
    path: Path,
    *,
    row: dict[str, object],
    selection_sha256: str,
) -> dict[str, object]:
    payload = _load_json_object(path)
    expected = {
        "seed": int(row["seed"]),
        "residual_bound": float(row["residual_bound"]),
        "config": "configs/agcrn_shanghai.yaml",
        "checkpoint": row["checkpoint"],
        "checkpoint_sha256": row["checkpoint_sha256"],
        "candidate_metrics_sha256": row["metrics_sha256"],
        "selection_sha256": selection_sha256,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"final metrics {key} mismatch for {path}")
    validate_flow_metrics_payload(payload.get("test_metrics"))
    return payload


def validate_final_evaluation(
    repo: Path,
    selection_path: Path,
    final_output: Path,
    metrics_dir: Path,
    *,
    taus: list[float],
    seeds: list[int],
    width: int,
    lr: float,
) -> list[Path]:
    selection, selection_sha256 = validate_selection_artifacts(
        repo, selection_path, taus=taus, seeds=seeds, width=width, lr=lr
    )
    report = _load_json_object(final_output)
    if (
        report.get("selection_sha256") != selection_sha256
        or report.get("selected") != selection["selected"]
        or report.get("selection_file") != str(selection_path.relative_to(repo))
        or report.get("evaluation_started_at", "") < selection["selection_completed_at"]
    ):
        raise ValueError("final evaluation report does not match selection")
    selected_rows = [
        row for row in selection["runs"]
        if float(row["residual_bound"]) == float(selection["selected"]["residual_bound"])
    ]
    report_rows = report.get("runs")
    if not isinstance(report_rows, list) or len(report_rows) != len(selected_rows):
        raise ValueError("final evaluation per-seed rows are incomplete")
    by_seed = {int(row["seed"]): row for row in report_rows}
    if set(by_seed) != {int(row["seed"]) for row in selected_rows}:
        raise ValueError("final evaluation seed set mismatch")
    paths = required_final_metrics(selection, metrics_dir)
    for row, path in zip(selected_rows, paths):
        payload = _validate_final_metrics(
            path, row=row, selection_sha256=selection_sha256
        )
        report_row = by_seed[int(row["seed"])]
        if (
            report_row.get("checkpoint") != row["checkpoint"]
            or report_row.get("residual_bound") != row["residual_bound"]
            or report_row.get("metrics") != str(path.relative_to(repo))
            or report_row.get("metrics_sha256") != _file_sha256(path)
            or report_row.get("test_metrics") != payload["test_metrics"]
        ):
            raise ValueError(f"final report row mismatch for seed {row['seed']}")
    return paths


def validation_only_main(args: argparse.Namespace, repo: Path) -> dict[str, object]:
    output = resolve_path(repo, args.output)
    metrics_dir = resolve_path(repo, args.metrics_dir)
    checkpoint_dir = resolve_path(repo, args.checkpoint_dir)
    log_dir = resolve_path(repo, args.log_dir)
    od_cache = resolve_path(repo, args.od_cache)
    for directory in (metrics_dir, checkpoint_dir, log_dir, od_cache.parent):
        directory.mkdir(parents=True, exist_ok=True)

    runs = [
        run_validation_candidate(
            repo, seed=seed, tau=tau, width=args.hidden_dim,
            lr=args.learning_rate, python=args.python,
            metrics_dir=metrics_dir, checkpoint_dir=checkpoint_dir,
            log_dir=log_dir, od_cache=od_cache,
        )
        for tau in args.taus for seed in args.seeds
    ]
    bound_means = {
        tau: float(sum(
            row["validation_station_score"]
            for row in runs if row["residual_bound"] == tau
        ) / len(args.seeds))
        for tau in args.taus
    }
    selected_tau, raw_best_tau = select_tau(bound_means)
    summary: dict[str, object] = {
        "mode": "validation_only",
        "protocol": {
            "taus": args.taus, "seeds": args.seeds,
            "hidden_dim": args.hidden_dim, "learning_rate": args.learning_rate,
            "near_tie": NEAR_TIE, "run_count": len(runs),
            "selection_metric": "mean validation station_score over protocol seeds",
            "config": "configs/agcrn_shanghai.yaml",
        },
        "runs": runs,
        "bound_means": {f"tau{tau:g}": value for tau, value in bound_means.items()},
        "selected": {
            "hidden_dim": args.hidden_dim, "learning_rate": args.learning_rate,
            "residual_bound": selected_tau,
        },
        "raw_minimum_tau": raw_best_tau,
        "manual_override_evidence": {
            "historical_tau": 7.5, "source": "configs/agcrn_shanghai.yaml",
            "applied_to_this_selection": False,
            "note": "preserved as historical author configuration; not a new main-protocol decision",
        },
        "selection_completed_at": _utc_now(),
    }
    # A resume with byte-identical candidate evidence keeps the original
    # selection timestamp, so the selection hash remains stable.
    if output.exists():
        try:
            previous = _load_json_object(output)
            current_without_time = {**summary, "selection_completed_at": None}
            previous_without_time = {**previous, "selection_completed_at": None}
            if previous_without_time == current_without_time:
                summary["selection_completed_at"] = previous["selection_completed_at"]
        except Exception:
            pass
    assert_no_test_fields(summary)
    save_json(output, summary)
    validate_selection_artifacts(
        repo, output, taus=args.taus, seeds=args.seeds,
        width=args.hidden_dim, lr=args.learning_rate,
    )
    print(f"saved and validated validation-only HPO selection {output}", flush=True)
    if args.selection_only:
        return summary

    final_output = resolve_path(repo, args.final_evaluation_output)
    final_metrics_dir = resolve_path(repo, args.final_metrics_dir or metrics_dir)
    final_metrics_dir.mkdir(parents=True, exist_ok=True)
    try:
        validate_final_evaluation(
            repo, output, final_output, final_metrics_dir, taus=args.taus,
            seeds=args.seeds, width=args.hidden_dim, lr=args.learning_rate,
        )
        print(f"reuse fully validated final evaluation {final_output}", flush=True)
        return summary
    except Exception as exc:
        print(f"final evaluation incomplete/stale: {exc}; repairing", flush=True)

    selection_sha256 = _file_sha256(output)
    evaluation_started_at = _utc_now()
    final_rows: list[dict[str, object]] = []
    for row in runs:
        if row["residual_bound"] != selected_tau:
            continue
        seed = int(row["seed"])
        tag = f"tau{selected_tau:g}_seed{seed}"
        final_metrics = final_metrics_dir / f"final_{tag}.json"
        raw_metrics = final_metrics_dir / f"final_{tag}.raw.json"
        final_log = log_dir / f"final_{tag}.log"
        try:
            payload = _validate_final_metrics(
                final_metrics, row=row, selection_sha256=selection_sha256
            )
            print(f"reuse validated final metrics {tag}", flush=True)
        except Exception:
            command = [
                args.python, "scripts/evaluate.py",
                "--config", "configs/agcrn_shanghai.yaml",
                "--checkpoint", str(row["checkpoint"]),
                "--output", str(raw_metrics.relative_to(repo)),
            ]
            with final_log.open("a") as handle:
                handle.write(f"\n=== {_utc_now()} post-selection {tag} ===\n")
                handle.flush()
                subprocess.run(
                    command, cwd=repo, check=True,
                    stdout=handle, stderr=subprocess.STDOUT,
                )
            raw = _load_json_object(raw_metrics)
            payload = {
                "seed": seed, "residual_bound": selected_tau,
                "config": "configs/agcrn_shanghai.yaml",
                "checkpoint": row["checkpoint"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "candidate_metrics_sha256": row["metrics_sha256"],
                "selection_sha256": selection_sha256,
                "test_metrics": raw,
            }
            save_json(final_metrics, payload)
            payload = _validate_final_metrics(
                final_metrics, row=row, selection_sha256=selection_sha256
            )
        final_rows.append({
            "seed": seed, "residual_bound": selected_tau,
            "config": "configs/agcrn_shanghai.yaml",
            "checkpoint": row["checkpoint"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "metrics": str(final_metrics.relative_to(repo)),
            "metrics_sha256": _file_sha256(final_metrics),
            "test_metrics": payload["test_metrics"],
        })
    final_report = {
        "selection_file": str(output.relative_to(repo)),
        "selection_sha256": selection_sha256,
        "selection_completed_at": summary["selection_completed_at"],
        "selection_file_mtime_ns": output.stat().st_mtime_ns,
        "evaluation_started_at": evaluation_started_at,
        "evaluation_finished_at": _utc_now(),
        "ordering": "selection JSON persisted before any final evaluation command",
        "selected": summary["selected"], "runs": final_rows,
    }
    save_json(final_output, final_report)
    validate_final_evaluation(
        repo, output, final_output, final_metrics_dir, taus=args.taus,
        seeds=args.seeds, width=args.hidden_dim, lr=args.learning_rate,
    )
    print(f"saved and validated post-selection final evaluation {final_output}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=str, default="python")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--taus", type=float, nargs="+", default=VALIDATION_TAUS)
    parser.add_argument("--seeds", type=int, nargs="+", default=VALIDATION_SEEDS)
    parser.add_argument("--hidden-dim", type=int, default=VALIDATION_HIDDEN_DIM)
    parser.add_argument("--learning-rate", type=float, default=VALIDATION_LR)
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/round1/json/hpo_validation_only.json"),
    )
    parser.add_argument(
        "--metrics-dir", type=Path,
        default=Path("outputs/round1/metrics/hpo_validation_only"),
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path,
        default=Path("outputs/round1/checkpoints/hpo_validation_only"),
    )
    parser.add_argument(
        "--log-dir", type=Path,
        default=Path("outputs/round1/logs/batch2/hpo"),
    )
    parser.add_argument(
        "--od-cache", type=Path,
        default=Path("outputs/round1/cache/od_prior_metroflow.npz"),
    )
    parser.add_argument(
        "--final-evaluation-output", type=Path,
        default=Path("outputs/round1/json/hpo_validation_only_final_test.json"),
    )
    parser.add_argument("--final-metrics-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    if args.validation_only:
        return validation_only_main(args, repo)
    if args.selection_only:
        parser.error("--selection-only requires --validation-only")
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
