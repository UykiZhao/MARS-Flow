"""Input-stress robustness of MARS-Flow on Shanghai.

Stages the released Shanghai checkpoints (the tau=7.5 base heads and the
tau=50 loose-bound heads) through OD-input stresses and reports the
station-score shift against the clean feed:

* ``od_missing``: 35 % of the OD-derived entries zeroed (a fixed RNG mask
  over stations x OD channels);
* ``od_unavailable``: every OD-derived input zeroed;
* ``od_noise``: i.i.d. N(0, 0.1) noise added to the OD-derived inputs.

OD-derived inputs are the three OD static station features
(``station_features[:, 4:7]``) and the three OD context channels (9:12),
which are rebuilt from the perturbed station features; nothing else is
touched and no model is retrained. Writes ``outputs/robustness_study.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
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

STRESS_SEED = 20260919
PARITY_TOLERANCE = 1e-3


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(repository_root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repository_root, text=True
    ).strip()


def _mean_sd(values: list[float]) -> dict[str, float | None]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else None,
    }


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _precompute_od_interventions(
    seeds: list[int], shape: tuple[int, ...]
) -> dict[int, dict[str, np.ndarray]]:
    """Draw keep/noise once per seed, preserving the legacy tau7.5 sequence."""
    if not seeds:
        raise ValueError("at least one seed is required")
    rng = np.random.default_rng(STRESS_SEED)
    interventions: dict[int, dict[str, np.ndarray]] = {}
    for seed in seeds:
        interventions[seed] = {
            "keep": (rng.random(shape) < 0.65).astype(np.float32),
            "noise": rng.normal(0.0, 0.1, shape).astype(np.float32),
        }
    return interventions


def _build_od_stress_variants(
    station_features: np.ndarray,
    intervention: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if station_features[:, 4:7].shape != intervention["keep"].shape:
        raise ValueError("station feature OD shape differs from cached intervention")
    missing = station_features.copy()
    missing[:, 4:7] *= intervention["keep"]
    unavailable = station_features.copy()
    unavailable[:, 4:7] = 0.0
    noisy = station_features.copy()
    noisy[:, 4:7] += intervention["noise"]
    return {
        "od_missing": missing,
        "od_unavailable": unavailable,
        "od_noise": noisy,
    }


class _PanelStressCache:
    """Reuse exact variants for equal bases, or the same draws for other bases."""

    def __init__(self, interventions: dict[int, dict[str, np.ndarray]]) -> None:
        self.interventions = interventions
        self._cache: dict[int, dict[str, object]] = {}

    def variants_for(
        self, seed: int, station_features: np.ndarray
    ) -> tuple[dict[str, np.ndarray], dict[str, object]]:
        intervention = self.interventions[seed]
        cached = self._cache.get(seed)
        base_equal = cached is not None and np.array_equal(
            cached["station_features"], station_features
        )
        if cached is None:
            variants = _build_od_stress_variants(station_features, intervention)
            self._cache[seed] = {
                "station_features": station_features.copy(),
                "variants": variants,
            }
            action = "cache_created"
        elif base_equal:
            variants = cached["variants"]
            action = "exact_variants_reused"
        else:
            variants = _build_od_stress_variants(station_features, intervention)
            action = "same_draws_regenerated_for_different_base"
        audit = {
            "keep_sha256": _array_sha256(intervention["keep"]),
            "noise_sha256": _array_sha256(intervention["noise"]),
            "station_features_sha256": _array_sha256(station_features),
            "variant_sha256": {
                name: _array_sha256(values) for name, values in variants.items()
            },
            "base_station_features_equal_to_cache": base_equal,
            "cache_action": action,
        }
        return variants, audit


def _panel_pairing_audit(
    seeds: list[int], records: dict[int, dict[str, dict[str, object]]]
) -> dict[str, object]:
    per_seed: dict[str, object] = {}
    for seed in seeds:
        panels = records[seed]
        keep_hashes = {row["keep_sha256"] for row in panels.values()}
        noise_hashes = {row["noise_sha256"] for row in panels.values()}
        station_equal = len(
            {row["station_features_sha256"] for row in panels.values()}
        ) == 1
        variant_names = ("od_missing", "od_unavailable", "od_noise")
        variants_equal = all(
            len({row["variant_sha256"][name] for row in panels.values()}) == 1
            for name in variant_names
        )
        per_seed[str(seed)] = {
            "panels": panels,
            "random_inputs_identical": len(keep_hashes) == 1 and len(noise_hashes) == 1,
            "station_features_identical": station_equal,
            "perturbed_arrays_identical": variants_equal if station_equal else None,
        }
    first_panel_rows = [records[seed][next(iter(records[seed]))] for seed in seeds]
    distinct = (
        len({row["keep_sha256"] for row in first_panel_rows}) == len(seeds)
        and len({row["noise_sha256"] for row in first_panel_rows}) == len(seeds)
    )
    return {
        "protocol": "keep and noise are precomputed once per seed in seed order and reused by every panel",
        "per_seed": per_seed,
        "all_panel_random_inputs_identical": all(
            row["random_inputs_identical"] for row in per_seed.values()
        ),
        "all_station_features_identical": all(
            row["station_features_identical"] for row in per_seed.values()
        ),
        "all_perturbed_arrays_identical_where_bases_match": all(
            row["perturbed_arrays_identical"] is not False
            for row in per_seed.values()
        ),
        "different_seed_interventions_distinct": distinct,
        "panel_count_per_seed": {
            str(seed): len(records[seed]) for seed in seeds
        },
    }


def _compare_unpaired_shifts(
    unpaired: dict[str, object], paired: dict[str, object], source: str
) -> dict[str, object]:
    comparison: dict[str, object] = {"source": source, "panels": {}}
    for panel, stresses in paired["panels"].items():
        panel_row: dict[str, object] = {}
        for stress, paired_row in stresses.items():
            unpaired_row = unpaired["panels"][panel][stress]
            per_seed: dict[str, object] = {}
            for seed, paired_values in paired_row["per_seed"].items():
                before = unpaired_row["per_seed"][seed]["shift"]
                after = paired_values["shift"]
                per_seed[seed] = {
                    "unpaired_shift": before,
                    "paired_shift": after,
                    "paired_minus_unpaired": after - before,
                }
            sd_difference = (
                paired_row["shift_sd"] - unpaired_row["shift_sd"]
                if paired_row["shift_sd"] is not None
                and unpaired_row["shift_sd"] is not None
                else None
            )
            panel_row[stress] = {
                "unpaired_shift_mean": unpaired_row["shift_mean"],
                "paired_shift_mean": paired_row["shift_mean"],
                "paired_minus_unpaired_shift_mean": paired_row["shift_mean"] - unpaired_row["shift_mean"],
                "unpaired_shift_sd": unpaired_row["shift_sd"],
                "paired_shift_sd": paired_row["shift_sd"],
                "paired_minus_unpaired_shift_sd": sd_difference,
                "per_seed": per_seed,
            }
        comparison["panels"][panel] = panel_row
    return comparison


def _load_model_with_station_features(
    checkpoint: dict,
    backbone: torch.nn.Module,
    station_features: np.ndarray,
    device: torch.device,
) -> MARSFlow:
    """Restore a checkpoint, then inject the stressed static station features."""
    stressed_features = np.array(station_features, dtype=np.float32, copy=True)
    model = MARSFlow(
        MARSFlowConfig(**checkpoint["model_config"]),
        backbone=backbone,
        station_features=stressed_features,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    with torch.no_grad():
        model.station_features.copy_(
            torch.as_tensor(
                stressed_features,
                dtype=model.station_features.dtype,
                device=model.station_features.device,
            )
        )
    return model


def _score_with_station_features(
    checkpoint: dict, data, config: dict, device: torch.device,
    station_features: np.ndarray,
    *,
    variant_override: str | None = None,
) -> float:
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    reliability = {
        name: values.cpu().numpy().astype(np.float32)
        for name, values in checkpoint["reliability"].items()
    }
    context = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        reliability=reliability,
    )
    # The context OD channels are rebuilt from the same perturbed array that
    # is injected into the restored model's station_features buffer.
    context = apply_checkpoint_context_keep(
        context, checkpoint, variant_override=variant_override
    )
    data_config = config["data"]
    _, _, test_loader, _ = make_loaders(
        data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        batch_size=int(data_config["batch_size"]),
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        num_workers=int(data_config.get("num_workers", 0)),
        context_features=context,
    )
    model = _load_model_with_station_features(
        checkpoint, backbone, station_features, device
    )
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for history, target, context_batch in test_loader:
            output = model(
                history.to(device), context_batch.to(device)
            )
            predictions.append(output["prediction"].cpu().numpy())
            targets.append(target.numpy())
    del model, backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return flow_metrics(np.concatenate(predictions), np.concatenate(targets))[
        "station_score"
    ]


def main(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/agcrn_shanghai.yaml"))
    parser.add_argument("--system", type=str, default="shanghai")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--base-prefix", type=str, default="mars_flow_agcrn")
    parser.add_argument("--loose-prefix", type=str, default="mars_flow_loose_bound")
    parser.add_argument("--output", type=Path, default=Path("outputs/robustness_study.json"))
    parser.add_argument(
        "--panels", nargs="+", choices=["tau7.5", "tau50"],
        default=["tau7.5", "tau50"],
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--compare-to",
        type=Path,
        default=None,
        help="optional preserved unpaired report for per-seed shift differences",
    )
    args = parser.parse_args(argv)
    started_at = _utc_now()
    started = time.perf_counter()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(args.device or str(config.get("device", "auto")))
    data = load_prepared_data(
        resolve_path(repository_root, config["data"]["prepared_path"])
    )

    report: dict[str, object] = {
        "system": args.system,
        "seeds": args.seeds,
        "panels": {},
        "protocol": {
            "stress_seed": STRESS_SEED,
            "panel_pairing": "one cached keep mask and noise draw per seed, reused by tau7.5 and tau50; exact variants reused when station_features match",
            "od_missing": "fixed RNG mask keeps 65% of station_features[:,4:7] entries",
            "od_unavailable": "zero station_features[:,4:7]",
            "od_noise": "add fixed-RNG N(0,0.1) to station_features[:,4:7]",
            "dual_pathway": "the same perturbed array is injected after checkpoint restore and rebuilds context channels 9:12",
            "clean": "checkpoint summary reference; an unperturbed recomputation must agree within 1e-3",
            "shift": "stressed station_score minus checkpoint-reference clean station_score",
            "statistics": "per-seed values and across-seed mean/sample SD only",
        },
        "inputs": {
            "config": str(resolve_path(repository_root, args.config).relative_to(repository_root)),
            "prepared_data": str(config["data"]["prepared_path"]),
            "checkpoint_patterns": {
                "tau7.5": f"checkpoints/{args.base_prefix}_{args.system}_seed<seed>.pt",
                "tau50": f"checkpoints/{args.loose_prefix}_{args.system}_seed<seed>.pt",
            },
        },
    }

    panel_prefixes = {"tau7.5": args.base_prefix, "tau50": args.loose_prefix}
    stress_cache: _PanelStressCache | None = None
    pairing_records: dict[int, dict[str, dict[str, object]]] = {
        seed: {} for seed in args.seeds
    }
    for panel in args.panels:
        prefix = panel_prefixes[panel]
        rows: dict[str, dict[str, object]] = {}
        for seed in args.seeds:
            checkpoint_path = resolve_path(
                repository_root,
                f"checkpoints/{prefix}_{args.system}_seed{seed}.pt",
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            station_features = (
                checkpoint["station_features"].cpu().numpy().astype(np.float32)
            )
            clean_features_control = station_features.copy()
            if stress_cache is None:
                stress_cache = _PanelStressCache(
                    _precompute_od_interventions(
                        args.seeds, station_features[:, 4:7].shape
                    )
                )
            clean = float(
                checkpoint["summary"]["test_metrics"]["station_score"]
            )
            summary = checkpoint.get("summary", {})
            has_context_metadata = (
                summary.get("variant") is not None or "context_keep" in summary
            )
            # Only the known legacy tau=7.5 base family may use this override.
            variant_override = (
                "base" if panel == "tau7.5" and not has_context_metadata else None
            )
            clean_recomputed = _score_with_station_features(
                checkpoint, data, config, device, station_features,
                variant_override=variant_override,
            )
            clean_delta = clean_recomputed - clean
            if abs(clean_delta) >= PARITY_TOLERANCE:
                raise RuntimeError(
                    f"clean parity failed for {panel} seed {seed}: "
                    f"recomputed={clean_recomputed}, reference={clean}, "
                    f"delta={clean_delta}"
                )
            print(
                f"{panel} seed {seed} clean: {clean_recomputed:.6f} "
                f"(reference {clean:.6f}, delta {clean_delta:+.2e})",
                flush=True,
            )

            variants, pairing_record = stress_cache.variants_for(
                seed, station_features
            )
            pairing_records[seed][panel] = pairing_record

            for name, perturbed in variants.items():
                score = _score_with_station_features(
                    checkpoint, data, config, device, perturbed,
                    variant_override=variant_override,
                )
                rows.setdefault(name, {"per_seed": {}})["per_seed"][str(seed)] = {
                    "stressed": score,
                    "clean": clean,
                    "shift": score - clean,
                    "clean_recomputed": clean_recomputed,
                    "clean_delta": clean_delta,
                }
                print(
                    f"{panel} seed {seed} {name}: {score:.4f} "
                    f"(clean {clean:.4f}, shift {score - clean:+.4f})",
                    flush=True,
                )
            if not np.array_equal(station_features, clean_features_control):
                raise RuntimeError(f"clean station features mutated for {panel} seed {seed}")
            del checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()

        panel_summary: dict[str, object] = {}
        for name, row in rows.items():
            stressed = [v["stressed"] for v in row["per_seed"].values()]
            clean_values = [v["clean"] for v in row["per_seed"].values()]
            shifts = [v["shift"] for v in row["per_seed"].values()]
            panel_summary[name] = {
                "per_seed": row["per_seed"],
                "stressed_mean": float(np.mean(stressed)),
                "stressed_sd": _mean_sd(stressed)["sd"],
                "clean_mean": float(np.mean(clean_values)),
                "clean_sd": _mean_sd(clean_values)["sd"],
                "shift_mean": float(np.mean(shifts)),
                "shift_sd": _mean_sd(shifts)["sd"],
            }
        report["panels"][panel] = panel_summary

    report["pairing_audit"] = _panel_pairing_audit(args.seeds, pairing_records)
    if args.compare_to is not None:
        compare_path = resolve_path(repository_root, args.compare_to)
        with compare_path.open(encoding="utf-8") as handle:
            unpaired = json.load(handle)
        report["unpaired_comparison"] = _compare_unpaired_shifts(
            unpaired, report, str(compare_path.relative_to(repository_root))
        )

    report["metadata"] = {
        "command": [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
        "git_branch": _git(repository_root, "branch", "--show-current"),
        "git_head": _git(repository_root, "rev-parse", "HEAD"),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "started_at": started_at,
        "ended_at": _utc_now(),
        "duration_seconds": time.perf_counter() - started,
    }
    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved robustness study to {args.output}")
    return report


if __name__ == "__main__":
    main()
