"""Deterministic baseline forecasters for the primary comparison table.

Evaluated on the protocol's chronological test origins, native passenger
counts, non-negative clipping before scoring (the manuscript's scoring
policy):

* Historical Average: training-period mean at the same within-day slot;
* seasonal naive: the observed value one operating day earlier;
* VAR: per-station ridge-regularized vector autoregression on the 12-step
  two-channel history (24 standardized lag features, ridge lambda 1.0),
  direct multi-output forecast of the three horizons and both channels;
* SVR: per-(station, horizon, channel) linear support vector regression
  (C=1, epsilon=0.1) on the same standardized lag features.

Standardization uses training-split statistics and predictions are
inverse-transformed before scoring. Deterministic, so each row is a single
value per system. Writes ``outputs/baselines_study_{system}.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mars_flow.data import chronological_splits, load_prepared_data
from mars_flow.metrics import flow_metrics
from mars_flow.utils import load_config, resolve_path, save_json


def main() -> dict[str, object]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--system", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    data_config = config["data"]
    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )
    values = data.values.astype(np.float64)
    time_keys = data.time_keys
    history_steps = int(config["model"]["history_steps"])
    horizon_steps = int(config["model"]["horizon_steps"])
    n_all = len(values) - history_steps - horizon_steps + 1
    train_slice, _, test_slice = chronological_splits(
        n_all,
        train_ratio=float(data_config["train_ratio"]),
        validation_ratio=float(data_config["validation_ratio"]),
        horizon_steps=horizon_steps,
    )
    train_index = np.arange(train_slice.start, train_slice.stop)
    test_index = np.arange(test_slice.start, test_slice.stop)
    slots_per_day = int(
        np.unique(time_keys[:, 0], return_counts=True)[1].max()
    )
    print(
        f"{args.system}: {len(train_index)} train / {len(test_index)} test "
        f"windows, {slots_per_day} slots/day",
        flush=True,
    )

    test_targets = np.stack(
        [
            values[w + history_steps: w + history_steps + horizon_steps]
            for w in test_index
        ]
    )
    report: dict[str, object] = {
        "system": args.system,
        "split_windows": [len(train_index), None, len(test_index)],
        "slots_per_day": slots_per_day,
        "models": {},
    }

    def record(name: str, prediction: np.ndarray) -> None:
        clipped = np.clip(prediction, 0.0, None)
        metrics = flow_metrics(clipped, test_targets)
        report["models"][name] = {"station_score": metrics["station_score"]}
        print(f"{name}: {metrics['station_score']:.4f}", flush=True)

    # --- Historical Average -------------------------------------------
    # Mean over training-period observations at the same within-day slot.
    train_stop = int(train_slice.stop) + history_steps + horizon_steps - 1
    slot_values: dict[int, list[np.ndarray]] = {}
    for t in range(train_stop):
        slot_values.setdefault(int(time_keys[t, 1]) % slots_per_day, []).append(
            values[t]
        )
    slot_mean = {
        slot: np.mean(np.stack(rows), axis=0) for slot, rows in slot_values.items()
    }
    prediction = np.empty_like(test_targets)
    for i, w in enumerate(test_index):
        for h in range(horizon_steps):
            slot = int(time_keys[w + history_steps + h, 1]) % slots_per_day
            prediction[i, h] = slot_mean[slot]
    record("historical_average", prediction)

    # --- seasonal naive (one operating day earlier) --------------------
    prediction = np.empty_like(test_targets)
    for i, w in enumerate(test_index):
        for h in range(horizon_steps):
            prediction[i, h] = values[w + history_steps + h - slots_per_day]
    record("seasonal_naive", prediction)

    # --- VAR / SVR on standardized lag features ------------------------
    # Features per station: the 12 x 2 history values, standardized with
    # training-split statistics.
    def build_xy(index: np.ndarray):
        feats = np.stack(
            [values[w: w + history_steps] for w in index]
        )  # [W, 12, S, 2]
        outs = np.stack(
            [
                values[w + history_steps: w + history_steps + horizon_steps]
                for w in index
            ]
        )  # [W, 3, S, 2]
        n_w, _, n_s, _ = feats.shape
        feats = feats.transpose(0, 2, 1, 3).reshape(n_w, n_s, -1)
        outs = outs.transpose(0, 2, 1, 3).reshape(n_w, n_s, -1)
        return feats, outs

    x_train, y_train = build_xy(train_index)
    x_test, _ = build_xy(test_index)
    feat_mean = x_train.mean(axis=(0, 1), keepdims=True)
    feat_std = x_train.std(axis=(0, 1), keepdims=True)
    feat_std = np.where(feat_std < 1e-8, 1.0, feat_std)
    x_train = (x_train - feat_mean) / feat_std
    x_test = (x_test - feat_mean) / feat_std
    out_mean = y_train.mean(axis=(0, 1), keepdims=True)
    out_std = y_train.std(axis=(0, 1), keepdims=True)
    out_std = np.where(out_std < 1e-8, 1.0, out_std)
    y_train_scaled = (y_train - out_mean) / out_std

    n_s = x_train.shape[1]
    # VAR: ridge per station, multi-output over 3 horizons x 2 channels.
    prediction = np.empty((len(test_index), n_s, horizon_steps * 2))
    lam = 1.0
    eye = np.eye(x_train.shape[-1] + 1)
    for s in range(n_s):
        design = np.concatenate(
            [x_train[:, s, :], np.ones((len(x_train), 1))], axis=1
        )
        gram = design.T @ design + lam * eye
        coef = np.linalg.solve(gram, design.T @ y_train_scaled[:, s, :])
        design_test = np.concatenate(
            [x_test[:, s, :], np.ones((len(x_test), 1))], axis=1
        )
        prediction[:, s, :] = design_test @ coef
    prediction = prediction * out_std + out_mean
    prediction = prediction.reshape(len(test_index), n_s, horizon_steps, 2)
    prediction = prediction.transpose(0, 2, 1, 3)
    record("var", prediction)

    # SVR: linear epsilon-SVR per (station, horizon, channel).
    from sklearn.svm import LinearSVR

    prediction = np.empty((len(test_index), n_s, horizon_steps * 2))
    for s in range(n_s):
        for o in range(horizon_steps * 2):
            model = LinearSVR(C=1.0, epsilon=0.1, dual=True, max_iter=20000)
            model.fit(x_train[:, s, :], y_train_scaled[:, s, o])
            prediction[:, s, o] = model.predict(x_test[:, s, :])
    prediction = prediction * out_std + out_mean
    prediction = prediction.reshape(len(test_index), n_s, horizon_steps, 2)
    prediction = prediction.transpose(0, 2, 1, 3)
    record("svr", prediction)

    save_json(resolve_path(repository_root, args.output), report)
    print(f"saved baselines study to {args.output}")
    return report


if __name__ == "__main__":
    main()
