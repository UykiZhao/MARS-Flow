"""Round-1 parity gate for released, non-HPO MARS-Flow head checkpoints.

The evaluator follows ``scripts.evaluate`` and ``scripts.dump_test_predictions``:
checkpoints and prepared data are read-only, legacy full-context heads require an
explicit base mapping, and a shared *unmasked* context cache is updated for each
seed before applying that checkpoint's recorded context mask.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.backbone import build_backbone, freeze
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.features import build_context_features
from mars_flow.metrics import flow_metrics
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.train_mars_flow import apply_checkpoint_context_keep

PARITY_TOLERANCE = 1e-3
MTGNN_OMISSION_REASON = (
    "unresolved MTGNN random dynamic-graph evaluation protocol on CPU and GPU; "
    "eval-time torch.rand_like tie-breaking makes per-batch graphs random"
)
MTGNN_OMISSION_DIAGNOSIS = (
    "third_party/MTGNN/layer.py:187 uses eval-time torch.rand_like tie-breaking; "
    "saturated tied edges produce different per-batch graphs on CPU and GPU. "
    "The checkpoint reference is one post-training draw without saved RNG state, "
    "so exact replay is unavailable. Deleting rand is invalid because it creates "
    "a low-index degenerate graph. Fixed-draw-seed multi-draw MC with one graph "
    "shared across the full batch per draw is a separate future protocol."
)
SYSTEM_CONFIGS = {
    "shanghai": "configs/agcrn_shanghai.yaml",
    "hangzhou": "configs/agcrn_hangzhou.yaml",
}
SYSTEM_STATIONS = {"shanghai": 302, "hangzhou": 80}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(repository_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repository_root, text=True
    ).strip()


def _backbone_family(config: dict[str, object]) -> str:
    if "cheb_k" in config or "embed_dim" in config:
        return "agcrn"
    if "steps_per_day" in config:
        suffix = config.get("time_encoding", "within_day")
        return f"staeformer_{suffix}"
    if "propalpha" in config:
        return "mtgnn"
    if "skip_channels" in config and "blocks" in config:
        return "gwnet"
    if "adjacency_path" in config:
        return "stgcn"
    return "station_gru"


def _system_for_checkpoint(path: Path, checkpoint: dict) -> str:
    stations = int(checkpoint["backbone_config"]["num_stations"])
    matches = [name for name, count in SYSTEM_STATIONS.items() if count == stations]
    if len(matches) != 1:
        raise ValueError(f"cannot identify prepared system for {path}: {stations} stations")
    return matches[0]


def _is_known_legacy_base(path: Path, system: str, family: str) -> bool:
    name = path.name
    if name in {"mars_flow.pt", "hangzhou_mars_flow.pt"}:
        return True
    patterns = {
        "agcrn": rf"mars_flow_agcrn_{system}_seed\d+\.pt",
        "station_gru": rf"mars_flow_gru_{system}_seed\d+\.pt",
    }
    pattern = patterns.get(family)
    return pattern is not None and re.fullmatch(pattern, name) is not None


def inventory_checkpoints(repository_root: Path) -> list[dict[str, object]]:
    """Inventory every top-level MARS head; HPO is intentionally out of scope."""
    checkpoint_dir = repository_root / "checkpoints"
    paths = sorted(checkpoint_dir.glob("mars_flow*.pt"))
    paths += sorted(checkpoint_dir.glob("hangzhou_mars_flow.pt"))
    rows: list[dict[str, object]] = []
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if "model_config" not in checkpoint or "summary" not in checkpoint:
            rows.append(
                {
                    "checkpoint": str(path.relative_to(repository_root)),
                    "eligible": False,
                    "omission_reason": "not a serialized MARS head checkpoint",
                }
            )
            continue
        system = _system_for_checkpoint(path, checkpoint)
        family = _backbone_family(checkpoint["backbone_config"])
        summary = checkpoint["summary"]
        recorded_variant = summary.get("variant")
        seed_match = re.search(r"_seed(\d+)\.pt$", path.name)
        metadata_seed = summary.get("backbone_metadata", {}).get("seed")
        seed = (
            int(seed_match.group(1))
            if seed_match
            else int(metadata_seed)
            if metadata_seed is not None
            else None
        )
        legacy = recorded_variant is None and "context_keep" not in summary
        eligible = not legacy or _is_known_legacy_base(path, system, family)
        rows.append(
            {
                "checkpoint": str(path.relative_to(repository_root)),
                "system": system,
                "backbone": family,
                "seed": seed,
                "seed_source": (
                    "filename" if seed_match else "backbone_metadata" if metadata_seed is not None else "not_recorded"
                ),
                "variant": recorded_variant or ("base" if legacy and eligible else None),
                "variant_override": "base" if legacy and eligible else None,
                "eligible": eligible,
                "omission_reason": (
                    "missing variant/context_keep metadata and not an approved legacy-base filename"
                    if not eligible
                    else None
                ),
            }
        )
    return rows


class SystemResources:
    def __init__(self, repository_root: Path, system: str, device: torch.device) -> None:
        self.system = system
        self.device = device
        self.config_path = repository_root / SYSTEM_CONFIGS[system]
        self.config = load_config(self.config_path)
        self.prepared_path = resolve_path(
            repository_root, self.config["data"]["prepared_path"]
        )
        self.data = load_prepared_data(self.prepared_path)
        self.context: np.ndarray | None = None
        self.context_shape: tuple[int, int, int] | None = None

    def context_for(
        self,
        model_config: MARSFlowConfig,
        station_features: np.ndarray,
        reliability: dict[str, np.ndarray],
    ) -> np.ndarray:
        shape = (
            model_config.history_steps,
            model_config.horizon_steps,
            model_config.num_stations,
        )
        if self.context is None or self.context_shape != shape:
            self.context = build_context_features(
                values=self.data.values,
                time_keys=self.data.time_keys,
                station_features=station_features,
                history_steps=model_config.history_steps,
                horizon_steps=model_config.horizon_steps,
                reliability=reliability,
            )
            self.context_shape = shape
        else:
            # Keep this cache unmasked. Only these channels are checkpoint-specific.
            for horizon_index in range(model_config.horizon_steps):
                self.context[:, horizon_index, :, 5:7] = reliability["absolute_mean"][horizon_index]
                self.context[:, horizon_index, :, 7:9] = reliability["signed_mean"][horizon_index]
                self.context[:, horizon_index, :, 9:12] = station_features[:, 4:7]
        return self.context


def evaluate_checkpoint(
    resources: SystemResources,
    checkpoint_path: Path,
    *,
    variant_override: str | None,
    dump_path: Path | None = None,
) -> dict[str, object]:
    device = resources.device
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    station_features = checkpoint["station_features"].cpu().numpy().astype(np.float32)
    reliability = {
        name: values.cpu().numpy().astype(np.float32)
        for name, values in checkpoint["reliability"].items()
    }
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    unmasked_context = resources.context_for(model_config, station_features, reliability)
    context_features = apply_checkpoint_context_keep(
        unmasked_context, checkpoint, variant_override=variant_override
    )
    data_config = resources.config["data"]
    _, _, test_loader, _ = make_loaders(
        resources.data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context_features,
        return_index=True,
    )
    model = MARSFlow(
        model_config, backbone=backbone, station_features=station_features
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    predictions: list[np.ndarray] = []
    backbones: list[np.ndarray] = []
    corrections: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    origins: list[np.ndarray] = []
    started = time.perf_counter()
    with torch.no_grad():
        for history, target, context_batch, index in test_loader:
            output = model(
                history.to(device), context_batch.to(device), origins=index.to(device)
            )
            if dump_path is not None:
                predictions.append(output["prediction"].cpu().numpy())
                backbones.append(output["backbone_prediction"].cpu().numpy())
                corrections.append(output["correction"].cpu().numpy())
                targets.append(target.numpy())
                origins.append(index.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    if dump_path is None:
        # Compute in batches through the same arrays without retaining all runs.
        # A second inference is avoided by collecting only the requested dump runs;
        # for parity-only runs use a compact metric accumulator below.
        raise AssertionError("dump_path is required by this collection path")

    prediction = np.concatenate(predictions)
    backbone_prediction = np.concatenate(backbones)
    target = np.concatenate(targets)
    correction = np.concatenate(corrections)
    origin_index = np.concatenate(origins)
    metrics = flow_metrics(prediction, target)
    reference = float(checkpoint["summary"]["test_metrics"]["station_score"])
    delta = float(metrics["station_score"] - reference)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dump_path,
        prediction=prediction.astype(np.float32),
        backbone=backbone_prediction.astype(np.float32),
        correction=correction.astype(np.float32),
        target=target.astype(np.float32),
        origins=origin_index.astype(np.int64),
    )
    result = {
        "recomputed": float(metrics["station_score"]),
        "reference": reference,
        "delta": delta,
        "status": "OK" if abs(delta) < PARITY_TOLERANCE else "MISMATCH",
        "inference_seconds": elapsed,
        "dump": str(dump_path),
    }
    del model, backbone, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def evaluate_checkpoint_parity(
    resources: SystemResources,
    checkpoint_path: Path,
    *,
    variant_override: str | None,
) -> dict[str, object]:
    """Memory-light parity path; prediction arrays stay batch-local."""
    device = resources.device
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    station_features = checkpoint["station_features"].cpu().numpy().astype(np.float32)
    reliability = {
        name: values.cpu().numpy().astype(np.float32)
        for name, values in checkpoint["reliability"].items()
    }
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    unmasked_context = resources.context_for(model_config, station_features, reliability)
    context_features = apply_checkpoint_context_keep(
        unmasked_context, checkpoint, variant_override=variant_override
    )
    data_config = resources.config["data"]
    _, _, test_loader, _ = make_loaders(
        resources.data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context_features,
        return_index=True,
    )
    model = MARSFlow(
        model_config, backbone=backbone, station_features=station_features
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    absolute_sum = np.zeros(2, dtype=np.float64)
    count = 0
    started = time.perf_counter()
    with torch.no_grad():
        for history, target, context_batch, index in test_loader:
            output = model(
                history.to(device), context_batch.to(device), origins=index.to(device)
            )
            error = torch.abs(output["prediction"].cpu() - target).double()
            absolute_sum += error.sum(dim=(0, 1, 2)).numpy()
            count += error.shape[0] * error.shape[1] * error.shape[2]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    entry_mae, exit_mae = absolute_sum / count
    recomputed = float(0.5 * (entry_mae + exit_mae))
    reference = float(checkpoint["summary"]["test_metrics"]["station_score"])
    delta = recomputed - reference
    result = {
        "recomputed": recomputed,
        "reference": reference,
        "delta": float(delta),
        "status": "OK" if abs(delta) < PARITY_TOLERANCE else "MISMATCH",
        "inference_seconds": elapsed,
    }
    del model, backbone, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/round1/json/parity_report.json"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        default=None,
        help="optional checkpoint filenames relative to checkpoints/ (for smoke only)",
    )
    parser.add_argument("--dump-variant", default="temporal_only")
    parser.add_argument("--dump-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--dump-dir", type=Path, default=Path("outputs/round1/smoke/preds"))
    parser.add_argument("--no-dump", action="store_true")
    parser.add_argument(
        "--omit-nondeterministic",
        nargs="*",
        default=[],
        help="diagnosed backbone families to report separately, never as parity OK",
    )
    parser.add_argument("--prior-parity", type=Path, default=None)
    parser.add_argument("--batch-diagnostics", type=Path, default=None)
    parser.add_argument("--historical-dump-report", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = build_parser().parse_args(argv)
    started_at = _utc_now()
    started = time.perf_counter()
    repository_root = Path(__file__).resolve().parents[1]
    device = select_device(args.device)
    inventory = inventory_checkpoints(repository_root)
    selected = [row for row in inventory if row["eligible"]]
    omitted = [row for row in inventory if not row["eligible"]]
    nondeterministic = [
        row for row in selected if row["backbone"] in args.omit_nondeterministic
    ]
    selected = [row for row in selected if row not in nondeterministic]
    smoke = args.checkpoints is not None
    if smoke:
        requested = {f"checkpoints/{name}" for name in args.checkpoints}
        selected = [row for row in selected if row["checkpoint"] in requested]
        missing = sorted(requested - {row["checkpoint"] for row in selected})
        if missing:
            raise ValueError(f"requested checkpoints missing or ineligible: {missing}")

    if nondeterministic and (
        args.prior_parity is None
        or args.batch_diagnostics is None
        or args.historical_dump_report is None
    ):
        raise ValueError(
            "nondeterministic omissions require prior parity, batch diagnostics, "
            "and historical dump evidence paths"
        )
    nondeterministic_omissions: list[dict[str, object]] = []
    if nondeterministic:
        prior_path = resolve_path(repository_root, args.prior_parity)
        batch_path = resolve_path(repository_root, args.batch_diagnostics)
        historical_path = resolve_path(repository_root, args.historical_dump_report)
        with prior_path.open(encoding="utf-8") as handle:
            prior = json.load(handle)
        with batch_path.open(encoding="utf-8") as handle:
            batch_observations = json.load(handle)
        with historical_path.open(encoding="utf-8") as handle:
            historical = json.load(handle)
        for row in nondeterministic:
            previous = [
                observation
                for observation in prior["runs"]
                if observation["checkpoint"] == row["checkpoint"]
            ]
            if not previous:
                raise ValueError(
                    f"no prior numerical evidence for {row['checkpoint']}"
                )
            seed = str(row["seed"])
            historical_row = historical["timing"][seed]
            historical_observation = {
                **historical_row,
                "reference": historical_row["reference_station_score"],
                "recomputed": historical_row["station_score"],
                "delta": historical_row["station_score"]
                - historical_row["reference_station_score"],
            }
            nondeterministic_omissions.append(
                {
                    **row,
                    "status": "omitted_nondeterministic",
                    "reason": MTGNN_OMISSION_REASON,
                    "diagnosis": MTGNN_OMISSION_DIAGNOSIS,
                    "observations": [
                        {
                            "source": str(prior_path.relative_to(repository_root)),
                            "observations": previous,
                        },
                        {
                            "source": str(batch_path.relative_to(repository_root)),
                            "observations": [
                                observation
                                for observation in batch_observations
                                if int(observation["seed"]) == row["seed"]
                            ],
                        },
                        {
                            "source": str(historical_path.relative_to(repository_root)),
                            "observations": [historical_observation],
                        },
                    ],
                }
            )

    resources = {
        system: SystemResources(repository_root, system, device)
        for system in {str(row["system"]) for row in selected}
    }
    dump_dir = resolve_path(repository_root, args.dump_dir)
    runs: list[dict[str, object]] = []
    dump_runs: list[dict[str, object]] = []
    for index, row in enumerate(selected, start=1):
        run = dict(row)
        checkpoint_path = repository_root / str(row["checkpoint"])
        should_dump = (
            not args.no_dump
            and row["system"] == "shanghai"
            and row["backbone"] == "agcrn"
            and row["variant"] == args.dump_variant
            and row["seed"] in args.dump_seeds
        )
        dump_path = (
            dump_dir / f"{args.dump_variant}_shanghai_seed{row['seed']}.npz"
            if should_dump
            else None
        )
        print(
            f"[{index}/{len(selected)}] {row['checkpoint']} "
            f"variant={row['variant']} override={row['variant_override']}",
            flush=True,
        )
        result: dict[str, object] = {}
        try:
            if dump_path is None:
                result = evaluate_checkpoint_parity(
                    resources[str(row["system"])],
                    checkpoint_path,
                    variant_override=row["variant_override"],
                )
            else:
                result = evaluate_checkpoint(
                    resources[str(row["system"])],
                    checkpoint_path,
                    variant_override=row["variant_override"],
                    dump_path=dump_path,
                )
                result["dump"] = str(dump_path.relative_to(repository_root))
                dump_runs.append(
                    {
                        "seed": row["seed"],
                        "variant": row["variant"],
                        "checkpoint": row["checkpoint"],
                        "dump": result["dump"],
                        "reference": result["reference"],
                        "recomputed": result["recomputed"],
                        "delta": result["delta"],
                        "status": result["status"],
                    }
                )
            run.update(result)
        except Exception as error:
            run.update(
                {
                    "reference": (
                        float(result["reference"]) if "reference" in result else None
                    ),
                    "recomputed": None,
                    "delta": None,
                    "status": "ERROR",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            print(f"ERROR: {error}", flush=True)
        run.pop("eligible", None)
        run.pop("omission_reason", None)
        runs.append(run)

    mismatch_count = sum(run["status"] != "OK" for run in runs)
    required = {
        "agcrn_shanghai_base": {"expected_seeds": [1, 2, 3, 4, 5]},
        "agcrn_hangzhou_base": {"expected_seeds": [1, 2, 3]},
        "agcrn_shanghai_no_context": {"expected_seeds": [1, 2, 3, 4, 5]},
        "agcrn_shanghai_temporal_only": {"expected_seeds": [1, 2, 3, 4, 5]},
        "agcrn_shanghai_static_only": {"expected_seeds": [1, 2, 3, 4, 5]},
        "agcrn_shanghai_temporal_static": {"expected_seeds": [1, 2, 3, 4, 5]},
    }
    for name, requirement in required.items():
        _, system, variant = name.split("_", 2)
        expected_seeds = set(requirement["expected_seeds"])
        checkpoint_stem = (
            f"mars_flow_agcrn_{system}"
            if variant == "base"
            else f"mars_flow_{variant}_{system}"
        )
        actual = sorted(
            {
                int(run["seed"])
                for run in runs
                if run["backbone"] == "agcrn"
                and run["system"] == system
                and run["variant"] == variant
                and run["seed"] in expected_seeds
                and (
                    Path(str(run["checkpoint"])).name
                    == f"{checkpoint_stem}_seed{run['seed']}.pt"
                )
            }
        )
        requirement["checkpoint_family"] = f"{checkpoint_stem}_seed<seed>.pt"
        requirement["checked_seeds"] = actual
        requirement["complete"] = actual == requirement["expected_seeds"]
    supplemental_base = {
        "agcrn_hangzhou_base_supplemental": sorted(
            int(run["seed"])
            for run in runs
            if run["variant"] == "base"
            and re.fullmatch(
                r"mars_flow_base_hangzhou_seed[45]\.pt",
                Path(str(run["checkpoint"])).name,
            )
        ),
        "agcrn_shanghai_profile_first": sorted(
            int(run["seed"])
            for run in runs
            if "mars_flow_profile_first_shanghai_" in str(run["checkpoint"])
        ),
        "agcrn_shanghai_profile_second": sorted(
            int(run["seed"])
            for run in runs
            if "mars_flow_profile_second_shanghai_" in str(run["checkpoint"])
        ),
    }

    required_incomplete = (
        [name for name, row in required.items() if not row["complete"]]
        if not smoke
        else []
    )
    dump_status = "OK" if len(dump_runs) >= 2 and all(row["status"] == "OK" for row in dump_runs) else "NOT_RUN"
    if not args.no_dump and not smoke and dump_status != "OK":
        dump_status = "MISMATCH"
        mismatch_count += 1
    if required_incomplete:
        mismatch_count += len(required_incomplete)
    report: dict[str, object] = {
        "summary": {
            "checked_count": len(runs),
            "mismatch_count": int(mismatch_count),
            "omitted_count": len(omitted) + len(nondeterministic_omissions),
            "tolerance": PARITY_TOLERANCE,
            "comparison": "abs(recomputed - checkpoint.summary.test_metrics.station_score) < 1e-3",
            "coverage": {
                "scope": "all top-level non-HPO MARS head checkpoints",
                "inventory_count": len(inventory),
                "eligible_count": sum(bool(row["eligible"]) for row in inventory),
                "selected_count": len(selected),
                "omitted_nondeterministic_count": len(nondeterministic_omissions),
                "smoke_selection": smoke,
                "by_system": dict(Counter(str(row["system"]) for row in runs)),
                "by_backbone": dict(Counter(str(row["backbone"]) for row in runs)),
                "by_variant": dict(Counter(str(row["variant"]) for row in runs)),
                "required_groups": required,
                "supplemental_base_groups": supplemental_base,
                "omissions": omitted,
                "hpo": "checkpoints/hpo excluded by protocol",
            },
        },
        "runs": runs,
        "nondeterministic_omissions": nondeterministic_omissions,
        "dump_parity": {
            "variant": args.dump_variant,
            "seeds": args.dump_seeds,
            "status": dump_status,
            "cache_protocol": "one unmasked context cache per system; restore each checkpoint mask without mutating cache",
            "runs": dump_runs,
        },
        "metadata": {
            "command": [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
            "git_branch": _git(repository_root, "branch", "--show-current"),
            "git_head": _git(repository_root, "rev-parse", "HEAD"),
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "started_at": started_at,
            "ended_at": _utc_now(),
            "duration_seconds": time.perf_counter() - started,
        },
    }
    output = resolve_path(repository_root, args.output)
    save_json(output, report)
    print(
        f"saved parity report to {output}: checked={len(runs)} mismatch={mismatch_count}",
        flush=True,
    )
    if mismatch_count:
        raise SystemExit(2)
    return report


if __name__ == "__main__":
    main()
