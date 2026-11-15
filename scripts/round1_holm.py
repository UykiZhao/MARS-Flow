"""Holm multiplicity correction for the declared Round-1 table families.

This is a no-training statistical recomputation.  Prediction/window-loss NPZ
files are preferred; head variants that have no dumped predictions are
restored from their frozen checkpoints solely to recompute test-window losses.
The only MTGNN input is the accepted D=512 shared-graph MC v1 artifact.

The four requested families are fixed before looking at any p-values:
Table 6 (8 comparisons), Table 7 (4 registered interval comparisons),
Table 8 (14), and Table 9 (12).  Table 5 transfer is an independently
disclosed additional family (5), so it cannot change the requested families'
Holm denominators or adjusted p-values.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Iterable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mars_flow.data import load_prepared_data
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.paired_analysis import _hierarchical_bootstrap, _window_errors
from scripts.train_mars_flow import VARIANTS

RNG_SEED = 20260916
REPLICATES = 10000
MTGNN_DRAWS = 512
REFERENCE_TOLERANCE = 1e-3
REQUESTED_FAMILIES = (
    "table6_strength",
    "table7_ablation",
    "table8_variants",
    "table9_controls",
)
ADDITIONAL_FAMILIES = ("table5_transfer",)
EXPECTED_FAMILY_COUNTS = {
    "table5_transfer": 5,
    "table6_strength": 8,
    "table7_ablation": 4,
    "table8_variants": 14,
    "table9_controls": 12,
}
FAMILY_METADATA = {
    "table5_transfer": {
        "table": "Table 5 (tab:transfer)",
        "manuscript_source": "manuscript/sections/tables/table_transfer_merged.tex",
        "role": "additional independently disclosed transfer family; Holm m=5; excluded from the requested Tables 6-9 denominators",
    },
    "table6_strength": {
        "table": "Table 6 (tab:strength-tiers)",
        "manuscript_source": "manuscript/sections/tables/table_strength_tiers.tex",
        "role": "requested family",
    },
    "table7_ablation": {
        "table": "Table 7 (tab:ablation)",
        "manuscript_source": "manuscript/sections/tables/table_ablation_merged.tex",
        "role": "requested family; the four comparisons explicitly registered with intervals",
    },
    "table8_variants": {
        "table": "Table 8 (tab:variants)",
        "manuscript_source": "manuscript/sections/tables/table_variant_study.tex",
        "role": "requested family",
    },
    "table9_controls": {
        "table": "Table 9 (tab:controls)",
        "manuscript_source": "manuscript/sections/tables/table_repaired_controls.tex",
        "role": "requested family; accepted Batch-2 independently tuned controls",
    },
}


@dataclass(frozen=True)
class Reference:
    path: str
    keys: tuple[str, ...]
    scale: float = 1.0


@dataclass(frozen=True)
class ComparisonSpec:
    comparison: str
    label: str
    family: str
    system: str
    kind: str
    seeds: tuple[int, ...]
    sign: str
    prefix: str | None = None
    base_prefix: str | None = None
    variant_prefix: str | None = None
    variant: str | None = None
    config: str | None = None
    control: str | None = None
    reference: Reference | None = None

    def definition(self) -> dict[str, object]:
        row: dict[str, object] = {
            "comparison": self.comparison,
            "label": self.label,
            "family": self.family,
            "system": self.system,
            "kind": self.kind,
            "seeds": list(self.seeds),
            "sign": self.sign,
        }
        for name in (
            "prefix", "base_prefix", "variant_prefix", "variant", "config",
            "control",
        ):
            value = getattr(self, name)
            if value is not None:
                row[name] = value
        if self.reference is not None:
            row["reference"] = {
                "path": self.reference.path,
                "keys": list(self.reference.keys),
                "scale": self.reference.scale,
                "absolute_tolerance": REFERENCE_TOLERANCE,
            }
        return row


def _ref(path: str, *keys: str, scale: float = 1.0) -> Reference:
    return Reference(path, tuple(keys), scale)


def _npz_spec(
    family: str,
    comparison: str,
    label: str,
    system: str,
    prefix: str,
    seeds: Iterable[int],
    reference: Reference,
) -> ComparisonSpec:
    return ComparisonSpec(
        comparison=comparison,
        label=label,
        family=family,
        system=system,
        kind="npz_backbone_minus_mars",
        seeds=tuple(seeds),
        sign="non-negative-clipped backbone window loss minus MARS-Flow window loss; positive favors MARS-Flow",
        prefix=prefix,
        reference=reference,
    )


def _checkpoint_spec(
    family: str,
    comparison: str,
    label: str,
    system: str,
    *,
    seeds: Iterable[int],
    variant: str,
    base_prefix: str | None = None,
    variant_prefix: str | None = None,
    prefix: str | None = None,
    sign: str,
    reference: Reference | None = None,
) -> ComparisonSpec:
    kind = "checkpoint_pair" if base_prefix is not None else "checkpoint_backbone_minus_mars"
    return ComparisonSpec(
        comparison=comparison,
        label=label,
        family=family,
        system=system,
        kind=kind,
        seeds=tuple(seeds),
        sign=sign,
        prefix=prefix,
        base_prefix=base_prefix,
        variant_prefix=variant_prefix,
        variant=variant,
        config=f"configs/agcrn_{system}.yaml",
        reference=reference,
    )


def build_family_specs() -> dict[str, tuple[ComparisonSpec, ...]]:
    """Return the complete, fixed membership; no result-dependent filtering."""
    families: dict[str, list[ComparisonSpec]] = {name: [] for name in (
        *REQUESTED_FAMILIES, *ADDITIONAL_FAMILIES
    )}

    transfer_specs = (
        ("shanghai_gwnet", "Shanghai Graph WaveNet", "shanghai", "gwnet_shanghai", "gwnet"),
        ("shanghai_staeformer_panel_global", "Shanghai STAEformer panel-global", "shanghai", "staeformer_pg_shanghai", "staeformer_pg"),
        ("shanghai_staeformer_within_day", "Shanghai STAEformer within-day", "shanghai", "staeformer_shanghai", "staeformer"),
        ("hangzhou_staeformer_within_day", "Hangzhou STAEformer within-day", "hangzhou", "staeformer_hangzhou", "staeformer"),
    )
    # Keep MTGNN in manuscript row order between Graph WaveNet and STAEformer.
    families["table5_transfer"].append(_npz_spec(
        "table5_transfer", "shanghai_gwnet", "Shanghai Graph WaveNet",
        "shanghai", "gwnet_shanghai", (1, 2, 3),
        _ref("outputs/transfer_analysis_gwnet_shanghai.json", "reduction_clipped_basis", "mean"),
    ))
    families["table5_transfer"].append(ComparisonSpec(
        comparison="shanghai_mtgnn_shared_graph_mc",
        label="Shanghai MTGNN shared-graph MC v1",
        family="table5_transfer",
        system="shanghai",
        kind="mtgnn_shared_graph_mc",
        seeds=(1, 2, 3),
        sign="draw-averaged non-negative-clipped backbone window loss minus draw-averaged MARS-Flow window loss; positive favors MARS-Flow",
        reference=_ref(
            "outputs/round1/json/mtgnn_shared_graph_mc.json",
            "training_seed_summary", "paired", "clipped_minus_mars",
            "overall", "station_score", "mean",
        ),
    ))
    for comparison, label, system, prefix, analysis_tag in transfer_specs[1:]:
        families["table5_transfer"].append(_npz_spec(
            "table5_transfer", comparison, label, system, prefix, (1, 2, 3),
            _ref(
                f"outputs/transfer_analysis_{analysis_tag}_{system}.json",
                "reduction_clipped_basis", "mean",
            ),
        ))

    for system, seeds in (("shanghai", (1, 2, 3, 4, 5)), ("hangzhou", (1, 2, 3))):
        families["table6_strength"].append(_npz_spec(
            "table6_strength", f"{system}_agcrn", f"{system.title()} AGCRN strong tier",
            system, f"agcrn_{system}", seeds,
            _ref(f"outputs/primary_analysis_{system}.json", "reduction_clipped_basis", "mean"),
        ))
        families["table6_strength"].append(_npz_spec(
            "table6_strength", f"{system}_stgcn", f"{system.title()} STGCN intermediate tier",
            system, f"stgcn_{system}", (1, 2, 3),
            _ref(f"outputs/transfer_analysis_stgcn_{system}.json", "reduction_clipped_basis", "mean"),
        ))
        weak_seeds = (1, 2, 3, 4, 5) if system == "shanghai" else (1, 2, 3)
        bound_seeds = (2, 3, 4, 5) if system == "shanghai" else (2, 3)
        weak_tag = "grush" if system == "shanghai" else "gruhz"
        ci_tag = "gru_sh_sb" if system == "shanghai" else "gru_hz_sb"
        families["table6_strength"].append(_checkpoint_spec(
            "table6_strength", f"{system}_gru", f"{system.title()} GRU weak tier",
            system, seeds=weak_seeds, variant="base", prefix=f"weak_gru_{system}",
            sign="non-negative GRU backbone window loss minus MARS-Flow window loss; positive favors MARS-Flow",
        ))
        families["table6_strength"].append(_checkpoint_spec(
            "table6_strength", f"{system}_gru_station_bound",
            f"{system.title()} GRU probe plus per-station bound", system,
            seeds=bound_seeds, variant="station_bound",
            prefix=f"checkpoints/mars_flow_station_bound_{weak_tag}",
            sign="non-negative GRU backbone window loss minus per-station-bound MARS-Flow window loss; positive favors MARS-Flow",
            reference=_ref("outputs/final_ci.json", ci_tag, "mean"),
        ))

    ablation_variants = (
        ("no_context", "No context bank"),
        ("static_only", "Static profile only"),
        ("temporal_static", "Temporal plus static profile"),
        ("loose_bound", "Loose bound tau=50"),
    )
    for variant, label in ablation_variants:
        families["table7_ablation"].append(_checkpoint_spec(
            "table7_ablation", f"shanghai_{variant}_minus_full",
            f"Shanghai {label} minus full model", "shanghai",
            seeds=(1, 2, 3, 4, 5), variant=variant,
            base_prefix="checkpoints/mars_flow_agcrn_shanghai",
            variant_prefix=f"checkpoints/mars_flow_{variant}_shanghai",
            sign="variant window loss minus full-model window loss; positive favors the full model",
            reference=_ref(
                "outputs/paired_analysis_ablation_shanghai.json", "variants", variant,
                "paired_gain_vs_base", "mean", scale=-1.0,
            ),
        ))

    variant_rows = (
        ("station_bound", "Per-station bound"),
        ("horizon_bound", "Per-horizon bound"),
        ("station_horizon_bound", "Per-station-horizon bound"),
        ("gru_encoder", "GRU history encoder"),
        ("spatial", "Neighbor context"),
        ("spatial_station_bound", "Neighbor plus per-station bound"),
    )
    for variant, label in variant_rows:
        for system, seeds in (("shanghai", (1, 2, 3, 4, 5)), ("hangzhou", (1, 2, 3))):
            analysis = (
                f"outputs/paired_analysis_shb_{system}.json"
                if variant == "station_horizon_bound"
                else f"outputs/paired_analysis_{system}.json"
            )
            families["table8_variants"].append(_checkpoint_spec(
                "table8_variants", f"{system}_agcrn_{variant}",
                f"{system.title()} AGCRN {label}", system, seeds=seeds, variant=variant,
                base_prefix=f"checkpoints/mars_flow_agcrn_{system}",
                variant_prefix=f"checkpoints/mars_flow_{variant}_{system}",
                sign="base-head window loss minus variant-head window loss; positive favors the variant",
                reference=_ref(analysis, "variants", variant, "paired_gain_vs_base", "mean"),
            ))
    for system, seeds in (("shanghai", (2, 3, 4, 5)), ("hangzhou", (2, 3))):
        weak_tag = "grush" if system == "shanghai" else "gruhz"
        ci_tag = "gru_sh_sb" if system == "shanghai" else "gru_hz_sb"
        families["table8_variants"].append(_checkpoint_spec(
            "table8_variants", f"{system}_gru_station_bound_vs_base",
            f"{system.title()} GRU probe per-station bound", system,
            seeds=seeds, variant="station_bound", base_prefix=f"weak_gru_{system}",
            variant_prefix=f"checkpoints/mars_flow_station_bound_{weak_tag}",
            sign="base-head window loss minus per-station-bound-head window loss; positive favors the variant",
            reference=_ref("outputs/final_ci.json", ci_tag, "variant_vs_base", "mean"),
        ))

    controls = (
        ("residual_mean", "Residual mean"),
        ("residual_median", "Residual median"),
        ("causal_ewma", "Causal EWMA"),
        ("ridge", "Ridge"),
        ("bounded_ridge", "Bounded Ridge"),
        ("same_context_ridge", "Same-context Ridge"),
    )
    for control, label in controls:
        for system, seeds in (("shanghai", (1, 2, 3, 4, 5)), ("hangzhou", (1, 2, 3))):
            families["table9_controls"].append(ComparisonSpec(
                comparison=f"{system}_{control}", label=f"{system.title()} {label}",
                family="table9_controls", system=system, kind="control_window_diff",
                seeds=seeds,
                sign="calibration-control window loss minus MARS-Flow window loss; positive favors MARS-Flow",
                control=control,
                reference=_ref(
                    f"outputs/round1/json/controls_independent_tuning_{system}.json",
                    "summary", control, "diff_mean",
                ),
            ))

    frozen = {name: tuple(rows) for name, rows in families.items()}
    for name, expected in EXPECTED_FAMILY_COUNTS.items():
        rows = frozen[name]
        if len(rows) != expected:
            raise AssertionError(f"{name} has {len(rows)} members, expected {expected}")
        identifiers = [row.comparison for row in rows]
        if len(set(identifiers)) != len(identifiers):
            raise AssertionError(f"duplicate comparison identifiers in {name}")
    return frozen


FAMILY_SPECS = build_family_specs()


def family_member_names() -> dict[str, tuple[str, ...]]:
    return {
        name: tuple(spec.comparison for spec in specs)
        for name, specs in FAMILY_SPECS.items()
    }


def two_sided_bootstrap_p(estimates: np.ndarray) -> float:
    """Finite-Monte-Carlo two-sided p, with no direction/one-sided shortcut."""
    values = np.asarray(estimates, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("bootstrap estimates must be a nonempty finite vector")
    denominator = len(values) + 1
    nonpositive = (1 + int(np.count_nonzero(values <= 0.0))) / denominator
    nonnegative = (1 + int(np.count_nonzero(values >= 0.0))) / denominator
    return float(min(1.0, 2.0 * min(nonpositive, nonnegative)))


def holm_adjust(comparisons: list[dict[str, object]]) -> list[dict[str, object]]:
    """Apply step-down Holm adjustment while preserving declared member order."""
    if not comparisons:
        raise ValueError("Holm adjustment requires at least one comparison")
    raw = np.asarray([row["p_raw"] for row in comparisons], dtype=np.float64)
    if not np.isfinite(raw).all() or np.any(raw < 0.0) or np.any(raw > 1.0):
        raise ValueError("all raw p-values must be finite and in [0,1]")
    m = len(comparisons)
    order = sorted(range(m), key=lambda index: raw[index])
    adjusted = np.empty(m, dtype=np.float64)
    ranks = np.empty(m, dtype=np.int64)
    running = 0.0
    for rank, index in enumerate(order, start=1):
        running = max(running, min(1.0, (m - rank + 1) * float(raw[index])))
        adjusted[index] = running
        ranks[index] = rank
    result: list[dict[str, object]] = []
    for index, original in enumerate(comparisons):
        row = dict(original)
        row.update({
            "p_holm": float(adjusted[index]),
            "rank": int(ranks[index]),
            "m": m,
            "reject_0.05": bool(adjusted[index] <= 0.05),
        })
        result.append(row)
    return result


def bootstrap_summary(
    diffs_by_seed: list[np.ndarray], *, replicates: int = REPLICATES,
    rng_seed: int = RNG_SEED,
) -> dict[str, object]:
    """Recompute one contrast from window losses, never from an existing CI."""
    if not diffs_by_seed or any(np.asarray(d).ndim != 1 or not len(d) for d in diffs_by_seed):
        raise ValueError("each seed must supply a nonempty one-dimensional difference series")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    diffs = [np.asarray(d, dtype=np.float64) for d in diffs_by_seed]
    if any(not np.isfinite(d).all() for d in diffs):
        raise ValueError("paired difference series contains non-finite values")
    rng = np.random.default_rng(rng_seed)
    estimates = _hierarchical_bootstrap(diffs, replicates=replicates, rng=rng)
    per_seed = [float(d.mean()) for d in diffs]
    block = max(1, int(np.ceil(min(len(d) for d in diffs) ** (1.0 / 3.0))))
    return {
        "mean": float(np.mean(per_seed)),
        "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
        "per_seed": per_seed,
        "ci95": [
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
        ],
        "p_raw": two_sided_bootstrap_p(estimates),
        "block": block,
        "replicates": int(replicates),
    }


def mtgnn_draw_mean_window_loss(window_mae: np.ndarray) -> np.ndarray:
    """Average [D,W,...] losses over draws and non-window axes, not over seeds."""
    values = np.asarray(window_mae, dtype=np.float64)
    if values.ndim < 2 or values.shape[0] < 1:
        raise ValueError("MTGNN window losses must have [draw,window,...] shape")
    if not np.isfinite(values).all():
        raise ValueError("MTGNN window losses contain non-finite values")
    axes = (0, *range(2, values.ndim))
    return values.mean(axis=axes)


def mtgnn_draw_mean_paired_difference(
    clipped_window_mae: np.ndarray, mars_window_mae: np.ndarray,
) -> np.ndarray:
    clipped = np.asarray(clipped_window_mae)
    mars = np.asarray(mars_window_mae)
    if clipped.shape != mars.shape:
        raise ValueError("paired MTGNN draw-wise losses must have identical shapes")
    return mtgnn_draw_mean_window_loss(clipped) - mtgnn_draw_mean_window_loss(mars)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_path(prefix: str, seed: int) -> str:
    if prefix == "weak_gru_shanghai":
        return (
            "checkpoints/mars_flow.pt" if seed == 1
            else f"checkpoints/mars_flow_gru_shanghai_seed{seed}.pt"
        )
    if prefix == "weak_gru_hangzhou":
        return (
            "checkpoints/hangzhou_mars_flow.pt" if seed == 1
            else f"checkpoints/mars_flow_gru_hangzhou_seed{seed}.pt"
        )
    return f"{prefix}_seed{seed}.pt"


class AnalysisContext:
    def __init__(self, repo: Path, device: torch.device) -> None:
        self.repo = repo
        self.device = device
        self.inputs: dict[str, Path] = {}
        self._json: dict[str, dict] = {}
        self._data: dict[str, object] = {}
        self._configs: dict[str, dict] = {}
        self._series: dict[tuple[str, str, str], np.ndarray] = {}
        self._mtgnn_manifest: dict | None = None

    def register(self, relative: str) -> Path:
        path = resolve_path(self.repo, Path(relative))
        if not path.is_file():
            raise FileNotFoundError(f"required input is missing: {relative}")
        self.inputs[relative] = path
        return path

    def read_json(self, relative: str) -> dict:
        if relative not in self._json:
            with self.register(relative).open(encoding="utf-8") as handle:
                self._json[relative] = json.load(handle)
        return self._json[relative]

    def config_and_data(self, relative: str) -> tuple[dict, object]:
        if relative not in self._configs:
            config = load_config(self.register(relative))
            prepared = config["data"]["prepared_path"]
            data = load_prepared_data(self.register(prepared))
            self._configs[relative] = config
            self._data[relative] = data
        return self._configs[relative], self._data[relative]

    def checkpoint_series(self, relative: str, config: str, variant: str) -> np.ndarray:
        keep = VARIANTS.get(variant, {}).get("context_keep", "keep_all_sentinel")
        key = (relative, config, str(keep))
        if key not in self._series:
            cfg, data = self.config_and_data(config)
            series = _window_errors(
                self.register(relative), data, cfg, self.device, context_keep=keep,
            ).astype(np.float64)
            if series.ndim != 2 or series.shape[1] != 2 or not np.isfinite(series).all():
                raise ValueError(f"invalid checkpoint window-loss series: {relative}")
            self._series[key] = series
        return self._series[key]

    def npz_differences(self, spec: ComparisonSpec) -> tuple[list[np.ndarray], dict]:
        assert spec.prefix is not None
        diffs: list[np.ndarray] = []
        files: list[str] = []
        origins_reference: np.ndarray | None = None
        for seed in spec.seeds:
            relative = f"outputs/preds/{spec.prefix}_seed{seed}.npz"
            files.append(relative)
            with np.load(self.register(relative), allow_pickle=False) as payload:
                required = {"prediction", "backbone", "target", "origins"}
                if not required <= set(payload.files):
                    raise KeyError(f"{relative} lacks {sorted(required - set(payload.files))}")
                prediction = np.asarray(payload["prediction"], dtype=np.float64)
                backbone = np.asarray(payload["backbone"], dtype=np.float64)
                target = np.asarray(payload["target"], dtype=np.float64)
                origins = np.asarray(payload["origins"], dtype=np.int64)
            if not (prediction.shape == backbone.shape == target.shape) or prediction.ndim != 4:
                raise ValueError(f"prediction/backbone/target shape mismatch in {relative}")
            mars = np.abs(prediction - target).mean(axis=(1, 2, 3))
            clipped = np.abs(np.clip(backbone, 0.0, None) - target).mean(axis=(1, 2, 3))
            diffs.append(clipped - mars)
            if origins_reference is None:
                origins_reference = origins
            elif not np.array_equal(origins, origins_reference):
                raise ValueError(f"window origins differ across seeds for {spec.comparison}")
        return diffs, {"kind": spec.kind, "prediction_npz": files}

    def checkpoint_differences(self, spec: ComparisonSpec) -> tuple[list[np.ndarray], dict]:
        assert spec.config is not None and spec.variant is not None
        diffs: list[np.ndarray] = []
        base_files: list[str] = []
        variant_files: list[str] = []
        for seed in spec.seeds:
            if spec.kind == "checkpoint_backbone_minus_mars":
                assert spec.prefix is not None
                relative = _checkpoint_path(spec.prefix, seed)
                variant_files.append(relative)
                series = self.checkpoint_series(relative, spec.config, spec.variant)
                # StationGRU uses a softplus output, so its backbone is already
                # non-negative and the second column needs no post-hoc clipping.
                diffs.append(series[:, 1] - series[:, 0])
                continue
            assert spec.base_prefix is not None and spec.variant_prefix is not None
            base_relative = _checkpoint_path(spec.base_prefix, seed)
            variant_relative = _checkpoint_path(spec.variant_prefix, seed)
            base_files.append(base_relative)
            variant_files.append(variant_relative)
            base = self.checkpoint_series(base_relative, spec.config, "base")
            variant = self.checkpoint_series(variant_relative, spec.config, spec.variant)
            if len(base) != len(variant):
                raise ValueError(f"window count mismatch for {spec.comparison} seed {seed}")
            base_minus_variant = base[:, 0] - variant[:, 0]
            if spec.family == "table7_ablation":
                diffs.append(-base_minus_variant)
            else:
                diffs.append(base_minus_variant)
        return diffs, {
            "kind": spec.kind,
            "config": spec.config,
            "base_checkpoints": base_files,
            "variant_or_single_checkpoints": variant_files,
            "evaluation": "frozen checkpoint inference only; no optimization or training",
        }

    def control_differences(self, spec: ComparisonSpec) -> tuple[list[np.ndarray], dict]:
        assert spec.control is not None
        diffs: list[np.ndarray] = []
        files: list[str] = []
        for seed in spec.seeds:
            relative = (
                "outputs/round1/preds/controls_independent_tuning/"
                f"controls_{spec.system}_seed{seed}_diffs.npz"
            )
            files.append(relative)
            with np.load(self.register(relative), allow_pickle=False) as payload:
                if spec.control not in payload.files:
                    raise KeyError(f"{relative} lacks control {spec.control}")
                diffs.append(np.asarray(payload[spec.control], dtype=np.float64))
        return diffs, {
            "kind": spec.kind,
            "window_diff_npz": files,
            "tuning_protocol": "accepted Batch-2 independent validation tuning",
        }

    def mtgnn_differences(self, spec: ComparisonSpec) -> tuple[list[np.ndarray], dict]:
        manifest_path = "outputs/round1/json/mtgnn_mc_manifest.json"
        if self._mtgnn_manifest is None:
            self._mtgnn_manifest = self.read_json(manifest_path)
        manifest = self._mtgnn_manifest
        assert manifest is not None
        if (
            manifest.get("protocol") != "round1 shared-graph MC v1"
            or manifest.get("verification_all_passed") is not True
            or int(manifest.get("draws", -1)) != MTGNN_DRAWS
        ):
            raise ValueError("MTGNN accepted shared-graph MC v1 D=512 gate failed")
        expected_draw_seeds = np.asarray(manifest["seeds"]["draw_seeds"], dtype=np.int64)
        diffs: list[np.ndarray] = []
        files: list[str] = []
        origins_reference: np.ndarray | None = None
        for seed in spec.seeds:
            relative = f"outputs/round1/preds/mtgnn_mc/mtgnn_shanghai_seed{seed}.npz"
            files.append(relative)
            with np.load(self.register(relative), allow_pickle=False) as payload:
                draw_seeds = np.asarray(payload["draw_seeds"], dtype=np.int64)
                origins = np.asarray(payload["origins"], dtype=np.int64)
                if not np.array_equal(draw_seeds, expected_draw_seeds):
                    raise ValueError(f"MTGNN draw sequence mismatch in {relative}")
                # Each array is loaded and reduced one at a time.  Draws are
                # averaged within a training seed and are never bootstrap seeds.
                clipped = mtgnn_draw_mean_window_loss(payload["clipped_window_mae"])
                mars = mtgnn_draw_mean_window_loss(payload["mars_window_mae"])
            if clipped.shape != mars.shape or len(clipped) != len(origins):
                raise ValueError(f"MTGNN window/origin mismatch in {relative}")
            diffs.append(clipped - mars)
            if origins_reference is None:
                origins_reference = origins
            elif not np.array_equal(origins, origins_reference):
                raise ValueError("MTGNN origins differ across training seeds")
        return diffs, {
            "kind": spec.kind,
            "draw_wise_window_loss_npz": files,
            "acceptance_manifest": manifest_path,
            "protocol": "round1 shared-graph MC v1",
            "draws_per_training_seed": MTGNN_DRAWS,
            "draw_aggregation": "arithmetic mean over all 512 draws within each training seed before paired seed/time-block bootstrap",
            "draws_are_independent_training_seeds": False,
            "legacy_single_draw_dump_used": False,
        }

    def differences(self, spec: ComparisonSpec) -> tuple[list[np.ndarray], dict]:
        if spec.kind == "npz_backbone_minus_mars":
            return self.npz_differences(spec)
        if spec.kind in {"checkpoint_pair", "checkpoint_backbone_minus_mars"}:
            return self.checkpoint_differences(spec)
        if spec.kind == "control_window_diff":
            return self.control_differences(spec)
        if spec.kind == "mtgnn_shared_graph_mc":
            return self.mtgnn_differences(spec)
        raise ValueError(f"unknown comparison kind: {spec.kind}")

    def reference_check(self, spec: ComparisonSpec, mean: float) -> dict | None:
        if spec.reference is None:
            return None
        value: object = self.read_json(spec.reference.path)
        for key in spec.reference.keys:
            if not isinstance(value, dict) or key not in value:
                raise KeyError(f"reference path not found: {spec.reference.path}: {spec.reference.keys}")
            value = value[key]
        expected = spec.reference.scale * float(value)
        delta = mean - expected
        if abs(delta) >= REFERENCE_TOLERANCE:
            raise ValueError(
                f"{spec.comparison} mean {mean} differs from reference {expected} by {delta}"
            )
        return {
            "path": spec.reference.path,
            "keys": list(spec.reference.keys),
            "scale": spec.reference.scale,
            "expected_mean": expected,
            "delta": delta,
            "absolute_tolerance": REFERENCE_TOLERANCE,
            "passed": True,
        }


def _pending_row(spec: ComparisonSpec, replicates: int) -> dict[str, object]:
    return {
        **spec.definition(),
        "status": "unverified",
        "mean": None,
        "ci95": [None, None],
        "p_raw": None,
        "p_holm": None,
        "rank": None,
        "m": len(FAMILY_SPECS[spec.family]),
        "reject_0.05": False,
        "block": None,
        "replicates": replicates,
        "source": {"kind": spec.kind},
        "protocol": "unverified because a necessary input is missing; no p-value was invented",
    }


def analyze_spec(
    context: AnalysisContext, spec: ComparisonSpec, *, replicates: int,
) -> dict[str, object]:
    diffs, source = context.differences(spec)
    summary = bootstrap_summary(diffs, replicates=replicates, rng_seed=RNG_SEED)
    reference_check = context.reference_check(spec, float(summary["mean"]))
    row: dict[str, object] = {
        **spec.definition(),
        "status": "verified",
        **summary,
        "source": source,
        "reference_crosscheck": reference_check,
        "rng_seed": RNG_SEED,
        "rng_scope": "generator reset to 20260916 independently for this fixed comparison",
        "protocol": {
            "null": "H0: mean(paired window-loss difference d) = 0",
            "alternative": "two-sided; direction is interpretive only",
            "resampling": "paired hierarchical bootstrap: resample training seeds, then independent circular moving blocks within each sampled seed",
            "block_rule": "ceil(n_win^(1/3)), using the shortest seed series",
            "ci95": "unadjusted percentile interval from the same 10000 bootstrap estimates; Holm adjusts p-values, not this interval",
            "p_value": "min(1, 2*min((1+#(est<=0))/(B+1),(1+#(est>=0))/(B+1)))",
            "mean_aggregation": "equal-weight mean of per-training-seed means",
        },
    }
    return row


def _conclusion_list(rows: list[dict[str, object]], surviving: bool) -> list[str]:
    return [
        str(row["comparison"]) for row in rows
        if row.get("status") == "verified" and bool(row.get("reject_0.05")) == surviving
    ]


def _code_diff_record(repo: Path) -> dict[str, object]:
    worktree = repo.parents[1]
    tracked = subprocess.check_output(
        ["git", "diff", "--", "code/MARS-Flow"], cwd=worktree,
    )
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "code/MARS-Flow"],
        cwd=worktree, text=True,
    ).splitlines()
    source_rows = []
    combined = hashlib.sha256(tracked)
    for relative in sorted(untracked):
        if not relative.endswith(".py"):
            continue
        content = (worktree / relative).read_bytes()
        combined.update(relative.encode() + b"\0" + content)
        source_rows.append({"path": relative, "sha256": hashlib.sha256(content).hexdigest()})
    return {
        "scope": "tracked git diff under code/MARS-Flow plus every untracked Python source hash",
        "tracked_diff": tracked.decode(),
        "tracked_diff_sha256": hashlib.sha256(tracked).hexdigest(),
        "untracked_python": source_rows,
        "combined_sha256": combined.hexdigest(),
    }


def _git_status(worktree: Path) -> str:
    return subprocess.check_output(
        ["git", "status", "--short", "--branch"], cwd=worktree, text=True,
    )


def _input_records(context: AnalysisContext) -> list[dict[str, object]]:
    records = [
        {
            "path": relative,
            "scope": "analysis_input",
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for relative, path in sorted(context.inputs.items())
    ]
    worktree = context.repo.parents[1]
    for metadata in FAMILY_METADATA.values():
        relative = str(metadata["manuscript_source"])
        path = worktree / relative
        if not path.is_file():
            raise FileNotFoundError(f"fixed table definition is missing: {relative}")
        records.append({
            "path": relative,
            "scope": "fixed_table_definition",
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        })
    return records


def resolve_holm_output_path(repo: Path, value: str | Path) -> Path:
    """Resolve a safe output: repo-relative Round-1 paths or absolute /tmp paths."""
    candidate = Path(value)
    resolved = candidate.resolve() if candidate.is_absolute() else (repo / candidate).resolve()
    manuscript = (repo.parents[1] / "manuscript").resolve()
    if resolved.is_relative_to(manuscript):
        raise ValueError("Holm outputs may not write to manuscript")
    if candidate.is_absolute():
        temporary_root = Path("/tmp").resolve()
        if resolved == temporary_root or not resolved.is_relative_to(temporary_root):
            raise ValueError("absolute Holm outputs must be files under /tmp")
        return resolved
    round1 = (repo / "outputs/round1").resolve()
    if resolved == round1 or not resolved.is_relative_to(round1):
        raise ValueError("relative Holm outputs must be files under outputs/round1")
    return resolved


def display_holm_path(repo: Path, path: Path) -> str:
    """Display repository outputs relatively and approved external outputs absolutely."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(repo.resolve()))
    except ValueError:
        return str(resolved)


def main(argv: list[str] | None = None) -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--output", type=Path, default=Path("outputs/round1/json/holm_round1.json"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/round1/json/holm_manifest.json"))
    args = parser.parse_args(argv)
    if args.replicates != REPLICATES:
        raise ValueError(f"the fixed Round-1 protocol requires --replicates {REPLICATES}")

    repo = Path(__file__).resolve().parents[1]
    worktree = repo.parents[1]
    output = resolve_holm_output_path(repo, args.output)
    manifest_output = resolve_holm_output_path(repo, args.manifest)
    started_at = _utc_now()
    status_before = _git_status(worktree)
    device = select_device(args.device)
    context = AnalysisContext(repo, device)
    families: dict[str, object] = {}
    uncovered: list[dict[str, str]] = []

    for family_name in (*REQUESTED_FAMILIES, *ADDITIONAL_FAMILIES):
        specs = FAMILY_SPECS[family_name]
        rows: list[dict[str, object]] = []
        for spec in specs:
            print(f"Holm loading {family_name}/{spec.comparison}", flush=True)
            try:
                row = analyze_spec(context, spec, replicates=args.replicates)
            except FileNotFoundError as error:
                row = _pending_row(spec, args.replicates)
                row["unverified_reason"] = str(error)
                uncovered.append({"family": family_name, "comparison": spec.comparison, "reason": str(error)})
            rows.append(row)
        complete = all(row["status"] == "verified" for row in rows)
        if complete:
            rows = holm_adjust(rows)
        else:
            # A partial family cannot receive a valid Holm adjustment.
            for row in rows:
                if row["status"] == "verified":
                    row.update({"p_holm": None, "rank": None, "m": len(rows), "reject_0.05": False})
        surviving = _conclusion_list(rows, True)
        not_surviving = _conclusion_list(rows, False)
        families[family_name] = {
            **FAMILY_METADATA[family_name],
            "complete": complete,
            "comparison_count": len(rows),
            "comparisons": rows,
            "surviving_count": len(surviving),
            "not_surviving_count": len(not_surviving),
            "surviving": surviving,
            "not_surviving": not_surviving,
            "unverified": [row["comparison"] for row in rows if row["status"] != "verified"],
            "member_definition": [spec.definition() for spec in specs],
        }
        print(
            f"Holm completed {family_name}: m={len(rows)}, "
            f"surviving={len(surviving)}, not_surviving={len(not_surviving)}, "
            f"unverified={len(rows) - len(surviving) - len(not_surviving)}",
            flush=True,
        )

    requested_complete = all(bool(families[name]["complete"]) for name in REQUESTED_FAMILIES)
    report: dict[str, object] = {
        "schema_version": 1,
        "generated_at": _utc_now(),
        "protocol": {
            "rng_seed": RNG_SEED,
            "replicates": REPLICATES,
            "bootstrap": "paired hierarchical seed resampling plus within-seed circular moving blocks; block=ceil(n_win^(1/3))",
            "p_value": "two-sided sign-tail bootstrap with +1 finite-Monte-Carlo correction, capped at 1",
            "holm": "within each fixed table family only: ascending p, (m-rank+1)*p, cumulative maximum, cap 1",
            "alpha": 0.05,
            "ci95_note": "same-protocol recomputation: per-comparison percentile bootstrap CIs from the same 10000 estimates; numerical equality with historical CIs is not claimed; Holm adjusts p-values only",
            "mtgnn": "only accepted D=512 shared-graph MC v1 draw-wise losses; average draws within each training seed before bootstrap",
        },
        "coverage": {
            "complete_for_requested_tables": requested_complete and not any(
                item["family"] in REQUESTED_FAMILIES for item in uncovered
            ),
            "requested_families": list(REQUESTED_FAMILIES),
            "additional_families": list(ADDITIONAL_FAMILIES),
            "requested_comparison_counts": {
                name: families[name]["comparison_count"] for name in REQUESTED_FAMILIES
            },
            "additional_comparison_counts": {
                name: families[name]["comparison_count"] for name in ADDITIONAL_FAMILIES
            },
            "uncovered": uncovered,
            "non_inferential_rows": [
                {
                    "family": "table7_ablation",
                    "row": "temporal_only",
                    "reason": "the manuscript explicitly registers four interval comparisons; temporal_only is displayed without an interval and was not added post hoc",
                }
            ],
            "table5_disclosure": "Table 5 was added as an independent family to cover transfer and MTGNN MC; its m=5 does not enter any Tables 6-9 correction",
        },
        "families": families,
    }
    save_json(output, report)

    environment = {
        "interpreter": sys.executable,
        "python_version": sys.version,
        "python_dont_write_bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "platform": platform.platform(),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    manifest = {
        "schema_version": 1,
        "started_at": started_at,
        "ended_at": _utc_now(),
        "command": [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
        "working_directory": str(repo),
        "git": {
            "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=worktree, text=True).strip(),
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=worktree, text=True).strip(),
            "status_before": status_before,
            "status_after": _git_status(worktree),
            "code_diff": _code_diff_record(repo),
        },
        "environment": environment,
        "inputs": _input_records(context),
        "family_definitions": {
            name: {
                **FAMILY_METADATA[name],
                "comparison_count": len(specs),
                "members": [spec.definition() for spec in specs],
            }
            for name, specs in FAMILY_SPECS.items()
        },
        "uncovered_items": uncovered,
        "coverage_complete_for_requested_tables": report["coverage"]["complete_for_requested_tables"],
        "table5_disclosure": report["coverage"]["table5_disclosure"],
        "output": {
            "path": display_holm_path(repo, output),
            "sha256": _sha256(output),
            "size_bytes": output.stat().st_size,
        },
        "no_training": True,
        "historical_json_overwritten": False,
    }
    save_json(manifest_output, manifest)
    print(f"saved {display_holm_path(repo, output)}", flush=True)
    print(f"saved {display_holm_path(repo, manifest_output)}", flush=True)
    return report


if __name__ == "__main__":
    main()
