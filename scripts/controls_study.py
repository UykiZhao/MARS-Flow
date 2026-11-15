"""Residual-calibration controls on the frozen AGCRN backbone.

Implements the post-processing references of the manuscript's controls
table as an offline computation on the released checkpoints, and pairs each
control against the matched MARS-Flow run with the paper's hierarchical
moving-block bootstrap (10,000 replicates, RNG seed 20260916, block rule
ceil(n_win ** (1/3))):

* station-horizon residual mean / median fitted on training residuals;
* a causal EWMA over chronologically ordered window residuals, initialized
  from the training-residual mean, one state per (station, horizon,
  channel), each horizon state updated only once the corresponding residual
  is observable, decay selected on validation;
* per-(station, horizon, channel) ridge / LASSO regressions of the training
  residual on the backbone prediction, regularization selected on
  validation, evaluated with and without the MARS-Flow output bound
  (correction clipped to +/- tau, output clipped at zero);
* a same-context bounded ridge that additionally receives the nine non-OD
  context channels.

All corrected outputs are clipped to non-negative counts before scoring,
identical to the manuscript's scoring policy. Writes
``outputs/controls_study_{system}.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.agcrn_backbone import build_backbone
from mars_flow.backbone import freeze
from mars_flow.data import (
    FlowWindowDataset,
    chronological_splits,
    load_prepared_data,
)
from mars_flow.features import build_context_features
from mars_flow.model import MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.paired_analysis import _hierarchical_bootstrap

RNG_SEED = 20260916
EWMA_DECAYS = [0.1, 0.3, 0.5, 0.7, 0.9]
RIDGE_LAMBDAS = [0.1, 1.0, 10.0, 100.0]
LASSO_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1]
LASSO_MAX_ITER = 50000
LASSO_TOL = 1e-6


def _backbone_predictions_all(
    checkpoint_path: Path, data, config: dict, device: torch.device
) -> np.ndarray:
    """Raw frozen-backbone predictions for every window origin."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = build_backbone(
        checkpoint["backbone_config"], checkpoint["backbone_state"], device
    )
    freeze(backbone)
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    dataset = FlowWindowDataset(
        data.values,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=int(config["data"]["batch_size"]), shuffle=False
    )
    parts = []
    with torch.no_grad():
        for history, _target in loader:
            parts.append(
                backbone(history.to(device))["prediction"].cpu().numpy()
            )
    del backbone, checkpoint
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(parts)  # [n_all_windows, horizon, station, channel]


def _context_all(checkpoint_path: Path, data, config: dict) -> np.ndarray:
    """Non-OD context channels (0:9) for every window origin."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    station_features = checkpoint["station_features"].cpu().numpy().astype(np.float32)
    reliability = {
        name: values.cpu().numpy().astype(np.float32)
        for name, values in checkpoint["reliability"].items()
    }
    model_config = MARSFlowConfig(**checkpoint["model_config"])
    context = build_context_features(
        values=data.values,
        time_keys=data.time_keys,
        station_features=station_features,
        history_steps=model_config.history_steps,
        horizon_steps=model_config.horizon_steps,
        reliability=reliability,
    )
    return context[:, :, :, 0:9]


def _station_score(loss_windows: np.ndarray) -> float:
    return float(loss_windows.mean())


def _score_from_predictions(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.abs(np.clip(prediction, 0.0, None) - target).mean())


def _window_losses(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.abs(np.clip(prediction, 0.0, None) - target).mean(axis=(1, 2, 3))


def _fit_ridge(features: np.ndarray, residual: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form ridge per unit. features [W, U, F], residual [W, U]."""
    ones = np.ones_like(features[..., :1])
    design = np.concatenate([ones, features], axis=-1).astype(np.float64)
    gram = np.einsum("wuf,wug->ufg", design, design)
    gram += lam * np.eye(design.shape[-1])
    rhs = np.einsum("wuf,wu->uf", design, residual.astype(np.float64))
    return np.linalg.solve(gram, rhs[..., None])[..., 0]  # [U, F+1]


def _apply_ridge(coef: np.ndarray, features: np.ndarray) -> np.ndarray:
    ones = np.ones_like(features[..., :1])
    design = np.concatenate([ones, features], axis=-1)
    return np.einsum("wuf,uf->wu", design, coef)


def _tune_ridge(
    features_train: np.ndarray,
    residual_train: np.ndarray,
    features_validation: np.ndarray,
    backbone_validation: np.ndarray,
    target_validation: np.ndarray,
    *,
    residual_bound: float | None,
    lambdas: list[float] = RIDGE_LAMBDAS,
) -> dict[str, object]:
    """Select one Ridge lambda using only its own validation predictions."""
    candidates: list[dict[str, float]] = []
    for lam in lambdas:
        coef = _fit_ridge(features_train, residual_train, lam)
        correction = _apply_ridge(coef, features_validation)
        if residual_bound is not None:
            correction = np.clip(
                correction, -residual_bound, residual_bound
            )
        prediction = backbone_validation + correction.reshape(
            backbone_validation.shape
        )
        candidates.append({
            "lambda": float(lam),
            "validation_station_score": _score_from_predictions(
                prediction, target_validation
            ),
        })
    selected = min(candidates, key=lambda row: row["validation_station_score"])
    return {
        "grid": [float(value) for value in lambdas],
        "candidates": candidates,
        "selected_lambda": selected["lambda"],
        "selected_validation_station_score": selected[
            "validation_station_score"
        ],
        "correction_bound": residual_bound,
    }


def _fit_lasso(
    features: np.ndarray, residual: np.ndarray, alpha: float
) -> tuple[np.ndarray, dict[str, object]]:
    """Fit on train-standardized features and map coefficients to raw scale."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso

    n_units = features.shape[1]
    coef = np.zeros((n_units, features.shape[-1] + 1))
    iterations: list[int] = []
    nonconverged_units: list[int] = []
    for unit in range(n_units):
        raw = np.asarray(features[:, unit, :], dtype=np.float64)
        mean = raw.mean(axis=0)
        scale = raw.std(axis=0)
        scale[scale < 1e-8] = 1.0
        standardized = (raw - mean) / scale
        model = Lasso(
            alpha=alpha, fit_intercept=True,
            max_iter=LASSO_MAX_ITER, tol=LASSO_TOL,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(standardized, residual[:, unit])
        if any(issubclass(item.category, ConvergenceWarning) for item in caught):
            nonconverged_units.append(unit)
        raw_coef = model.coef_ / scale
        raw_intercept = model.intercept_ - float(raw_coef @ mean)
        coef[unit] = np.concatenate([[raw_intercept], raw_coef])
        iterations.append(int(model.n_iter_))
    diagnostics = {
        "alpha": float(alpha),
        "feature_standardization": "per-unit training mean/std; coefficients mapped to raw scale",
        "max_iter": LASSO_MAX_ITER,
        "tol": LASSO_TOL,
        "nonconverged_units": nonconverged_units,
        "nonconverged_unit_count": len(nonconverged_units),
        "max_iterations_observed": max(iterations, default=0),
        "mean_iterations": float(np.mean(iterations)) if iterations else 0.0,
    }
    return coef, diagnostics


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--system", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--head-prefix", type=str, default="mars_flow_agcrn")
    parser.add_argument("--dump-prefix", type=str, required=True)
    parser.add_argument("--residual-bound", type=float, default=7.5)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-pattern", type=str, default=None)
    parser.add_argument("--dump-pattern", type=str, default=None)
    parser.add_argument("--diff-output-pattern", type=str, default=None)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(args.device or str(config.get("device", "auto")))
    data = load_prepared_data(
        resolve_path(repository_root, config["data"]["prepared_path"])
    )
    history_steps = int(config["model"]["history_steps"])
    horizon_steps = int(config["model"]["horizon_steps"])
    n_all = len(data.values) - history_steps - horizon_steps + 1
    train_slice, val_slice, test_slice = chronological_splits(
        n_all,
        train_ratio=float(config["data"]["train_ratio"]),
        validation_ratio=float(config["data"]["validation_ratio"]),
        horizon_steps=horizon_steps,
    )
    train_index = np.arange(train_slice.start, train_slice.stop)
    val_index = np.arange(val_slice.start, val_slice.stop)
    test_index = np.arange(test_slice.start, test_slice.stop)
    print(
        f"windows: train {len(train_index)} val {len(val_index)} "
        f"test {len(test_index)}",
        flush=True,
    )
    targets_all = np.stack(
        [
            data.values[w + history_steps: w + history_steps + horizon_steps]
            for w in range(n_all)
        ]
    )  # [W, horizon, station, channel]
    train_target = targets_all[train_index]
    val_target = targets_all[val_index]
    test_target = targets_all[test_index]

    rng = np.random.default_rng(RNG_SEED)
    report: dict[str, object] = {
        "system": args.system,
        "seeds": args.seeds,
        "split_windows": [len(train_index), len(val_index), len(test_index)],
        "controls": {},
    }

    for seed in args.seeds:
        checkpoint_pattern = args.checkpoint_pattern or (
            f"checkpoints/{args.head_prefix}_{args.system}_seed{{seed}}.pt"
        )
        checkpoint_path = resolve_path(
            repository_root,
            Path(checkpoint_pattern.format(seed=seed, system=args.system)),
        )
        backbone_pred = _backbone_predictions_all(
            checkpoint_path, data, config, device
        )
        context_all = _context_all(checkpoint_path, data, config)
        bb_train = backbone_pred[train_index]
        bb_val = backbone_pred[val_index]
        bb_test = backbone_pred[test_index]

        dump_pattern = args.dump_pattern or (
            f"outputs/preds/{args.dump_prefix}_seed{{seed}}.npz"
        )
        with np.load(
            resolve_path(
                repository_root,
                dump_pattern.format(seed=seed, system=args.system),
            )
        ) as dump:
            mars_prediction = np.asarray(dump["prediction"], dtype=np.float64)
            dump_target = np.asarray(dump["target"], dtype=np.float64)
        if not np.allclose(dump_target, test_target, atol=1e-4):
            raise AssertionError("dump targets do not align with test origins")
        mars_window = _window_losses(mars_prediction, test_target)

        residual_train = train_target - bb_train  # [W, h, s, c]
        w_train, horizon, stations, channels = residual_train.shape
        flat_train = residual_train.reshape(w_train, -1)

        controls: dict[str, np.ndarray] = {}
        corrections: dict[str, np.ndarray] = {}

        # --- station-horizon residual mean / median -------------------
        corrections["residual_mean"] = np.broadcast_to(
            residual_train.mean(axis=0)[None], bb_test.shape
        ).copy()
        corrections["residual_median"] = np.broadcast_to(
            np.median(residual_train, axis=0)[None], bb_test.shape
        ).copy()

        # --- causal EWMA over all window origins ----------------------
        residual_all = targets_all - backbone_pred
        init = residual_train.mean(axis=0)  # [h, s, c]

        def ewma_predictions(decay: float) -> np.ndarray:
            """Backbone + EWMA correction at every origin; update the horizon-h
            state with the residual of origin w-h-1 before predicting origin w
            (its target slot is the last observed history slot of w)."""
            state = init.copy()
            predictions = np.empty_like(backbone_pred)
            for w in range(n_all):
                for h in range(horizon_steps):
                    source = w - h - 1
                    if source >= 0:
                        state[h] = (
                            decay * state[h]
                            + (1.0 - decay) * residual_all[source, h]
                        )
                predictions[w] = backbone_pred[w] + state
            return predictions

        best_decay, best_score = None, np.inf
        for decay in EWMA_DECAYS:
            predictions = ewma_predictions(decay)
            score = _score_from_predictions(predictions[val_index], val_target)
            if score < best_score:
                best_score, best_decay = score, decay
        ewma_all = ewma_predictions(decay_or(best_decay))
        corrections["causal_ewma"] = ewma_all[test_index] - bb_test
        report.setdefault("ewma_decay", {})[str(seed)] = best_decay

        # --- ridge / lasso on the backbone prediction -----------------
        feat_train = bb_train.reshape(w_train, -1, 1)
        flat_val = (val_target - bb_val).reshape(len(bb_val), -1)
        feat_val = bb_val.reshape(len(bb_val), -1, 1)
        feat_test = bb_test.reshape(len(bb_test), -1, 1)

        ridge_tuning = _tune_ridge(
            feat_train, flat_train, feat_val, bb_val, val_target,
            residual_bound=None,
        )
        bounded_ridge_tuning = _tune_ridge(
            feat_train, flat_train, feat_val, bb_val, val_target,
            residual_bound=args.residual_bound,
        )
        best_lam = float(ridge_tuning["selected_lambda"])
        bounded_lam = float(bounded_ridge_tuning["selected_lambda"])
        coef = _fit_ridge(feat_train, flat_train, best_lam)
        ridge_test = _apply_ridge(coef, feat_test).reshape(bb_test.shape)
        coef_bounded = _fit_ridge(feat_train, flat_train, bounded_lam)
        bounded_ridge_test = _apply_ridge(coef_bounded, feat_test).reshape(
            bb_test.shape
        )
        corrections["ridge"] = ridge_test
        corrections["bounded_ridge"] = np.clip(
            bounded_ridge_test, -args.residual_bound, args.residual_bound
        )
        report.setdefault("ridge_lambda", {})[str(seed)] = best_lam
        report.setdefault("tuning", {})[str(seed)] = {
            "ridge": ridge_tuning,
            "bounded_ridge": bounded_ridge_tuning,
        }

        best_alpha, best_alpha_score = None, np.inf
        lasso_candidates: list[dict[str, object]] = []
        lasso_coefficients: dict[float, np.ndarray] = {}
        for alpha in LASSO_ALPHAS:
            coef_l, diagnostics = _fit_lasso(feat_train, flat_train, alpha)
            lasso_coefficients[alpha] = coef_l
            score = _score_from_predictions(
                (bb_val + _apply_ridge(coef_l, feat_val).reshape(bb_val.shape)),
                val_target,
            )
            lasso_candidates.append({
                **diagnostics, "validation_station_score": score,
            })
            if score < best_alpha_score:
                best_alpha_score, best_alpha = score, alpha
        nonconverged = [
            row["alpha"] for row in lasso_candidates
            if row["nonconverged_unit_count"] > 0
        ]
        if nonconverged:
            raise RuntimeError(
                f"Lasso convergence failure for {args.system} seed {seed}, "
                f"alphas={nonconverged}"
            )
        lasso_test = _apply_ridge(
            lasso_coefficients[best_alpha], feat_test
        ).reshape(bb_test.shape)
        corrections["lasso"] = lasso_test
        report.setdefault("lasso_alpha", {})[str(seed)] = best_alpha
        report["tuning"][str(seed)]["lasso"] = {
            "grid": LASSO_ALPHAS,
            "candidates": lasso_candidates,
            "selected_alpha": best_alpha,
            "selected_validation_station_score": best_alpha_score,
            "all_candidates_converged": True,
        }

        # --- same-context bounded ridge (non-OD context channels) -----
        # Units are (horizon, station, channel); the nine context channels
        # are shared by the entry/exit channels of the same (horizon,
        # station).
        def ctx_features(bb: np.ndarray, ctx: np.ndarray) -> np.ndarray:
            n_w = len(bb)
            feat = np.concatenate(
                [
                    bb[..., None],
                    np.broadcast_to(
                        ctx[:, :, :, None, :], bb.shape[:3] + (2, 9)
                    ),
                ],
                axis=-1,
            )
            return feat.reshape(n_w, -1, feat.shape[-1])

        context_tuning = _tune_ridge(
            ctx_features(bb_train, context_all[train_index]), flat_train,
            ctx_features(bb_val, context_all[val_index]), bb_val, val_target,
            residual_bound=args.residual_bound,
        )
        context_lam = float(context_tuning["selected_lambda"])
        coef_ctx = _fit_ridge(
            ctx_features(bb_train, context_all[train_index]), flat_train,
            context_lam,
        )
        report["tuning"][str(seed)]["same_context_ridge"] = context_tuning
        ctx_test_correction = _apply_ridge(
            coef_ctx, ctx_features(bb_test, context_all[test_index])
        ).reshape(bb_test.shape)
        corrections["same_context_ridge"] = np.clip(
            ctx_test_correction, -args.residual_bound, args.residual_bound
        )

        seed_rows: dict[str, object] = {}
        window_diffs: dict[str, np.ndarray] = {}
        for name, correction in corrections.items():
            prediction = bb_test + correction
            window = _window_losses(prediction, test_target)
            diff = window - mars_window  # positive favors MARS-Flow
            window_diffs[name] = diff
            seed_rows[name] = {
                "station_score": _station_score(window),
                "diff_per_seed": float(diff.mean()),
                "_window_diff": diff,
            }
        diff_pattern = args.diff_output_pattern or (
            f"outputs/preds/controls_{args.system}_seed{{seed}}_diffs.npz"
        )
        diff_path = resolve_path(
            repository_root,
            diff_pattern.format(seed=seed, system=args.system),
        )
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            diff_path,
            **{name: diff.astype(np.float32) for name, diff in window_diffs.items()},
            mars_window=mars_window.astype(np.float32),
        )
        report["controls"][str(seed)] = seed_rows
        print(
            f"seed {seed}: "
            + " ".join(
                f"{name} {row['station_score']:.4f}"
                for name, row in seed_rows.items()
            ),
            flush=True,
        )
        del backbone_pred, context_all
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate paired intervals across seeds.
    names = list(next(iter(report["controls"].values())).keys())
    summary: dict[str, object] = {}
    for name in names:
        diffs = [
            report["controls"][str(seed)][name]["_window_diff"]
            for seed in args.seeds
        ]
        estimates = _hierarchical_bootstrap(
            diffs, replicates=args.replicates, rng=rng
        )
        per_seed = [float(d.mean()) for d in diffs]
        summary[name] = {
            "station_score_mean": float(
                np.mean(
                    [
                        report["controls"][str(seed)][name]["station_score"]
                        for seed in args.seeds
                    ]
                )
            ),
            "diff_mean": float(np.mean(per_seed)),
            "diff_per_seed": per_seed,
            "ci95": [
                float(np.percentile(estimates, 2.5)),
                float(np.percentile(estimates, 97.5)),
            ],
        }
    for seed_rows in report["controls"].values():
        for row in seed_rows.values():
            row.pop("_window_diff", None)
    report["summary"] = summary
    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved controls study to {args.output}")
    return report


def decay_or(value):
    return 0.5 if value is None else value


if __name__ == "__main__":
    main()
