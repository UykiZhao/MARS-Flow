from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from mars_flow.backbone import build_backbone, freeze
from mars_flow.crossfit import checkpoint_evaluation_reliability
from mars_flow.data import load_prepared_data, make_loaders
from mars_flow.features import build_context_features
from mars_flow.metrics import flow_metrics
from mars_flow.model import MARSFlow, MARSFlowConfig
from mars_flow.utils import load_config, resolve_path, save_json, select_device
from scripts.train_mars_flow import VARIANTS, apply_checkpoint_context_keep


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write and fsync a same-directory temporary NPZ before replacing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Dump per-window test predictions (corrected, raw backbone, "
            "correction, target) for a list of MARS-Flow checkpoints, with an "
            "inference timing and peak-memory profile per checkpoint."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/mars_flow.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--checkpoint-pattern",
        type=str,
        default="checkpoints/mars_flow_agcrn_shanghai_seed{seed}.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/preds"))
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default=None,
        help="explicit variant override; use 'base' for legacy full-context "
        "checkpoints without variant metadata",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="agcrn_shanghai",
        help="dump file prefix inside --output-dir",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="dump_report.json",
        help="timing/report JSON name inside --output-dir",
    )
    parser.add_argument(
        "--backbone-only",
        action="store_true",
        help="profile the frozen backbone alone (no head): inference time and "
        "peak memory of backbone-only prediction over the test split",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repository_root = Path(__file__).resolve().parents[1]
    config = load_config(resolve_path(repository_root, args.config))
    device = select_device(str(config.get("device", "auto")))
    data_config = config["data"]

    data = load_prepared_data(
        resolve_path(repository_root, data_config["prepared_path"])
    )

    context: np.ndarray | None = None
    report: dict[str, object] = {
        "seeds": [], "timing": {},
        "config": str(resolve_path(repository_root, args.config).relative_to(repository_root)),
        "data_batch_size": int(data_config["batch_size"]),
        "checkpoint_pattern": args.checkpoint_pattern,
        "output_prefix": args.output_prefix,
    }
    output_dir = resolve_path(repository_root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        checkpoint_path = resolve_path(
            repository_root, Path(args.checkpoint_pattern.format(seed=seed))
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if "backbone_config" in checkpoint:
            backbone_config = checkpoint["backbone_config"]
            backbone_state = checkpoint["backbone_state"]
        else:  # raw backbone checkpoint
            backbone_config = checkpoint["config"]
            backbone_state = checkpoint["model_state"]
        backbone = build_backbone(backbone_config, backbone_state, device)
        freeze(backbone)
        needs_origins = bool(getattr(backbone, "requires_origins", False))

        if args.backbone_only:
            _, _, test_loader, _ = make_loaders(
                data.values,
                history_steps=int(config["model"]["history_steps"]),
                horizon_steps=int(config["model"]["horizon_steps"]),
                batch_size=int(data_config["batch_size"]),
                train_ratio=float(data_config["train_ratio"]),
                validation_ratio=float(data_config["validation_ratio"]),
                num_workers=int(data_config.get("num_workers", 0)),
                return_index=needs_origins,
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            predictions, targets = [], []
            with torch.no_grad():
                for batch in test_loader:
                    history, target = batch[0], batch[1]
                    index = batch[-1].to(device) if needs_origins else None
                    output = backbone(history.to(device), origins=index)
                    predictions.append(
                        output["prediction"].cpu().numpy()
                    )
                    targets.append(target.numpy())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds = time.perf_counter() - started
            peak_mib = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            metrics = flow_metrics(
                np.concatenate(predictions), np.concatenate(targets)
            )
            print(
                f"seed {seed} (backbone only): "
                f"station_score={metrics['station_score']:.6f} "
                f"inference={inference_seconds:.3f}s peak={peak_mib:.1f}MiB"
            )
            report["seeds"].append(seed)
            report["timing"][str(seed)] = {
                "inference_seconds": inference_seconds,
                "peak_mib": peak_mib,
                "station_score_raw": metrics["station_score"],
            }
            del backbone, checkpoint
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        station_features = (
            checkpoint["station_features"].cpu().numpy().astype(np.float32)
        )
        reliability = checkpoint_evaluation_reliability(checkpoint)
        model_config = MARSFlowConfig(**checkpoint["model_config"])

        if context is None:
            context = build_context_features(
                values=data.values,
                time_keys=data.time_keys,
                station_features=station_features,
                history_steps=model_config.history_steps,
                horizon_steps=model_config.horizon_steps,
                reliability=reliability,
            )
        else:
            # Only channels 5:9 depend on the per-seed residual profile;
            # temporal and OD channels are identical across seeds.
            absolute_mean = reliability["absolute_mean"]
            signed_mean = reliability["signed_mean"]
            for horizon_index in range(model_config.horizon_steps):
                context[:, horizon_index, :, 5:7] = absolute_mean[horizon_index]
                context[:, horizon_index, :, 7:9] = signed_mean[horizon_index]

        # Keep the cached context unmasked so each checkpoint restores its own
        # training mask without accumulating masks across seeds.
        context_features = apply_checkpoint_context_keep(
            context, checkpoint, variant_override=args.variant
        )
        _, _, test_loader, split_slices = make_loaders(
            data.values,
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
            model_config,
            backbone=backbone,
            station_features=station_features,
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        predictions, backbones, targets, corrections, origins = [], [], [], [], []
        with torch.no_grad():
            for batch in test_loader:
                history, target, context_batch, index = batch
                history = history.to(device)
                context_batch = context_batch.to(device)
                index = index.to(device)
                output = model(history, context_batch, origins=index)
                predictions.append(output["prediction"].cpu().numpy())
                backbones.append(output["backbone_prediction"].cpu().numpy())
                corrections.append(output["correction"].cpu().numpy())
                targets.append(target.numpy())
                origins.append(index.cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - started
        peak_mib = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )

        prediction = np.concatenate(predictions)
        backbone_prediction = np.concatenate(backbones)
        target = np.concatenate(targets)
        correction = np.concatenate(corrections)
        origin_index = np.concatenate(origins)

        metrics = flow_metrics(prediction, target)
        reference = checkpoint["summary"]["test_metrics"]["station_score"]
        delta = abs(metrics["station_score"] - reference)
        status = "OK" if delta < 1e-3 else "MISMATCH"
        print(
            f"seed {seed}: station_score={metrics['station_score']:.6f} "
            f"reference={reference:.6f} delta={delta:.2e} [{status}] "
            f"inference={inference_seconds:.3f}s peak={peak_mib:.1f}MiB"
        )
        report["seeds"].append(seed)
        report["timing"][str(seed)] = {
            "inference_seconds": inference_seconds,
            "peak_mib": peak_mib,
            "station_score": metrics["station_score"],
            "reference_station_score": reference,
            "backbone_station_score_raw": flow_metrics(
                backbone_prediction, target
            )["station_score"],
        }
        atomic_savez(
            output_dir / f"{args.output_prefix}_seed{seed}.npz",
            prediction=prediction.astype(np.float32),
            backbone=backbone_prediction.astype(np.float32),
            correction=correction.astype(np.float32),
            target=target.astype(np.float32),
            origins=origin_index.astype(np.int64),
        )
        del model, backbone, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_json(output_dir / args.report_name, report)
    print(f"saved dumps to {output_dir}")


if __name__ == "__main__":
    main()
