#!/usr/bin/env python3
"""Train acoustic waveform regressors for MMAUD V1 prism localization."""

import argparse
import csv
import json
import os
import platform
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mmaud3d.acoustic_data import (
    MP3_SAMPLE_RATE,
    AcousticWindowDataset,
    build_acoustic_rows,
)
from mmaud3d.acoustic_models import AudioRepresentation, create_acoustic_model
from mmaud3d.acoustic_table_models import (
    MODEL_DEFAULT_REPR,
    SKLEARN_MODEL_NAMES,
    TABLE_MODEL_NAMES,
)

_SKLEARN_TRAINING_META = {
    "svr": ("sklearn.svm.SVR", "epsilon-SVR"),
    "rf": ("sklearn.ensemble.RandomForestRegressor", "MSE"),
}
from mmaud3d.gcc_phat_localizer import (
    TdoaResidualError,
    calibrate_array_to_leica,
    gcc_phat_delays,
    localize_tdoa,
)
from mmaud3d.metrics import coordinate_statistics, localization_metrics


_MODEL_CHOICES = (
    "1dcnn",
    "lstm",
    "bilstm",
    "mamba",
    "gcc-phat",
) + TABLE_MODEL_NAMES


CSV_FIELDS = [
    "experiment_id", "timestamp_utc", "status", "model_name", "representation",
    "encoded_audio_sample_rate", "target_sample_rate", "window_seconds",
    "training_machine", "gpu_model", "cpu_model", "ram_gb", "epochs",
    "best_epoch", "learning_rate", "batch_size", "optimizer", "weight_decay",
    "loss_function", "random_seed", "dataset_name", "dataset_version", "modality",
    "train_split", "val_split", "test_split", "coordinate_frame",
    "coordinate_unit", "total_parameters", "trainable_parameters",
    "training_time_seconds", "inference_latency_ms", "inference_fps",
    "peak_gpu_memory_allocated_gb", "peak_gpu_memory_reserved_gb",
    "mean_euclidean_error_m", "median_error_m", "p95_error_m", "mae_x_m",
    "mae_y_m", "mae_z_m", "rmse_3d_m", "max_error_m", "train_samples",
    "val_samples", "test_samples", "config_path", "checkpoint_path", "notes",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="MMAUD V1 acoustic-to-3D-prism regression training"
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=_MODEL_CHOICES,
    )
    parser.add_argument(
        "--repr",
        dest="representation",
        choices=AudioRepresentation.REPRESENTATIONS,
        default="gcc-phat",
        help="Audio representation; default: GCC-PHAT features.",
    )
    default_data_root = (
        r"I:\Data\Anti-UAV\MMAUD\v1"
        if os.name == "nt"
        else "/mnt/i/Data/Anti-UAV/MMAUD/v1"
    )
    parser.add_argument(
        "--data-root",
        "--data_path",
        dest="data_root",
        default=default_data_root,
        help="Dataset root containing the extracted V1 recordings.",
    )
    parser.add_argument("--val", required=True,
                        help="Validation recording name(s), comma-separated.")
    parser.add_argument("--test", required=True,
                        help="Held-out test recording name(s), comma-separated.")
    parser.add_argument("--max-sync-delta-ms", type=float, default=None)
    parser.add_argument("--max-audio-gap-ms", type=float, default=100.0)
    parser.add_argument("--window-seconds", type=float, default=None)
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=41_800,
        help=(
            "Decoded feature sample rate. The paper reports 41.8 kHz; source MP3 "
            "frames are decoded at 48 kHz and resampled to this rate."
        ),
    )
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--hop-length", type=int, default=None)
    parser.add_argument("--n-mels", type=int, default=64)
    parser.add_argument("--n-mfcc", type=int, default=40)
    parser.add_argument("--wave-patch-ms", type=float, default=10.0)
    parser.add_argument("--spatial-max-lag-ms", type=float, default=1.0)
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.2,
        help=(
            "Fraction of each validation/test recording used for GCC-PHAT "
            "calibration; those samples are excluded from metrics."
        ),
    )
    parser.add_argument(
        "--gcc-speed-of-sound",
        type=float,
        default=343.0,
        help="Speed of sound in air in m/s for direct GCC-PHAT localization.",
    )
    parser.add_argument("--output-dir", default="runs/mmaud_acoustic")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--results-csv", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--lr", "--learning-rate", dest="learning_rate", type=float, default=1e-4,
        help="AdamW learning rate (default: 1e-4).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument(
        "--lstm-layers",
        type=int,
        default=8,
        help="BiLSTM depth for --model bilstm (MMAUD SpatialAudio default: 8).",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=256,
        help="BiLSTM embedding width for --model bilstm (default: 256).",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load pretrained wav2vec2 / AST weights when available.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=200,
        help="Number of trees for --model rf (default: 200).",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dataset-version", default="V1")
    parser.add_argument("--coordinate-frame", default="leica_relative")
    parser.add_argument("--coordinate-unit", default="m")
    parser.add_argument("--notes", default="")
    args = parser.parse_args(argv)
    if args.model in MODEL_DEFAULT_REPR:
        args.representation = MODEL_DEFAULT_REPR[args.model]
    if args.model == "bilstm":
        # MMAUD SpatialAudio production recipe: 0.5 s MFCC @ n_fft=2048 / hop=512.
        args.representation = "mfcc"
        if args.window_seconds is None:
            args.window_seconds = 0.5
        if args.hop_length is None:
            args.hop_length = 512
        if args.n_fft == parser.get_default("n_fft"):
            args.n_fft = 2_048
        if args.n_mels == parser.get_default("n_mels"):
            args.n_mels = 128
    if args.max_sync_delta_ms is None:
        args.max_sync_delta_ms = 20.0 if args.model == "gcc-phat" else 100.0
    if args.window_seconds is None:
        args.window_seconds = 0.2 if args.model == "gcc-phat" else 1.0
    if args.epochs < 1 or args.batch_size < 1 or args.hidden_size < 1:
        parser.error("--epochs, --batch-size, and --hidden-size must be positive.")
    if args.lstm_layers < 1 or args.embed_dim < 2 or args.embed_dim % 2:
        parser.error("--lstm-layers must be positive and --embed-dim must be even.")
    if args.early_stopping_patience < 1:
        parser.error("--early-stopping-patience must be positive.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--lr/--learning-rate must be finite and positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative.")
    if args.sample_rate < 1 or args.n_fft < 2:
        parser.error("--sample-rate must be positive and --n-fft must exceed one.")
    if not np.isfinite(args.window_seconds) or args.window_seconds <= 0:
        parser.error("--window-seconds must be finite and positive.")
    if not np.isfinite(args.max_sync_delta_ms) or args.max_sync_delta_ms <= 0:
        parser.error("--max-sync-delta-ms must be finite and positive.")
    if args.n_mels < 1 or args.n_mfcc < 1 or args.n_mfcc > args.n_mels:
        parser.error("Require 1 <= --n-mfcc <= --n-mels.")
    if args.hop_length is not None and args.hop_length < 1:
        parser.error("--hop-length must be positive.")
    if not 0.0 < args.calibration_fraction < 1.0:
        parser.error("--calibration-fraction must be between zero and one.")
    if not np.isfinite(args.gcc_speed_of_sound) or args.gcc_speed_of_sound <= 0:
        parser.error("--gcc-speed-of-sound must be finite and positive.")
    if args.model == "gcc-phat" and args.representation != "gcc-phat":
        parser.error("--model gcc-phat requires --repr gcc-phat.")
    if args.model == "gcc-phat" and args.device == "cuda":
        parser.error("--model gcc-phat runs on CPU and does not use --device cuda.")
    if args.model == "bilstm" and args.representation != "mfcc":
        parser.error("--model bilstm requires --repr mfcc.")
    if args.model in MODEL_DEFAULT_REPR and args.representation != MODEL_DEFAULT_REPR[args.model]:
        parser.error(
            f"--model {args.model} requires --repr {MODEL_DEFAULT_REPR[args.model]}."
        )
    if args.model in SKLEARN_MODEL_NAMES and args.device == "cuda":
        parser.error(
            f"--model {args.model} runs on CPU and does not use --device cuda."
        )
    if args.n_estimators < 1:
        parser.error("--n-estimators must be positive.")
    if args.pretrained and args.model not in ("wav2vec2", "ast"):
        parser.error("--pretrained is only supported for --model wav2vec2 or ast.")
    return args


def _default_results_csv(model_name, representation, test_sequences, timestamp=None):
    timestamp = timestamp or datetime.now(timezone.utc)
    test_slug = "_".join(sorted(
        "".join(char.lower() for char in item if char.isalnum())
        for item in test_sequences.split(",") if item.strip()
    ))
    month_year = timestamp.strftime("%m_%Y")
    return Path("results") / (
        f"acoustic_{model_name}_{representation}_{test_slug}_{month_year}.csv"
    )


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable.")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_loader(dataset, batch_size, shuffle, workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def _run_epoch(model, loader, optimizer, criterion, device, coord_mean, coord_std):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_items = 0
    for audio, targets in loader:
        audio = audio.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        normalized_targets = (targets - coord_mean) / coord_std
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(audio)
            loss = criterion(predictions, normalized_targets)
            if training:
                loss.backward()
                optimizer.step()
        item_count = audio.shape[0]
        total_loss += float(loss.detach().item()) * item_count
        total_items += item_count
    return total_loss / max(total_items, 1)


class _EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best_loss = float("inf")
        self.epochs_without_improvement = 0

    def update(self, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.epochs_without_improvement = 0
            return True, False
        self.epochs_without_improvement += 1
        return False, self.epochs_without_improvement >= self.patience


def _release_cuda_memory(*objects):
    for obj in objects:
        del obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def _predict(model, loader, device, coord_mean, coord_std):
    model.eval()
    predictions, targets = [], []
    for audio, labels in loader:
        audio = audio.to(device, non_blocking=True)
        prediction = model(audio) * coord_std + coord_mean
        predictions.append(prediction.detach().cpu().numpy())
        targets.append(labels.detach().cpu().numpy())
        del audio, prediction
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(predictions), np.concatenate(targets)


def _measure_latency(model, dataset, device, warmup=10, runs=30):
    model.eval()
    sample = dataset[0][0].unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    del sample
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return elapsed * 1000.0 / runs


def _hardware_info(device):
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    ram_gb = ""
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except ImportError:
        pass
    return {
        "training_machine": socket.gethostname(),
        "gpu_model": gpu,
        "cpu_model": platform.processor() or platform.machine(),
        "ram_gb": ram_gb,
    }


def _append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def _create_dataset(
    rows,
    packet_tables,
    split,
    args,
    cache_dir,
    align_by_timestamps=False,
):
    return AcousticWindowDataset(
        rows,
        packet_tables,
        split,
        cache_dir,
        sample_rate=args.sample_rate,
        window_seconds=args.window_seconds,
        align_by_timestamps=align_by_timestamps,
    )


def run_gcc_phat_experiment(args):
    rows, counts, packet_tables = build_acoustic_rows(
        args.data_root,
        args.val,
        args.test,
        max_sync_delta_ms=args.max_sync_delta_ms,
        window_seconds=args.window_seconds,
        max_audio_gap_ms=args.max_audio_gap_ms,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
    )
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "audio_cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = (
        f"gcc-phat_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    results_csv = (
        Path(args.results_csv)
        if args.results_csv
        else _default_results_csv(args.model, args.representation, args.test)
    )
    config_path = output_dir / f"{run_id}_config.json"
    calibration_path = output_dir / f"{run_id}_calibration.json"
    calibration_records = {}
    evaluated = {}
    all_test_predictions = []
    all_test_targets = []
    inference_seconds = []

    for split in (args.val_split, args.test_split):
        dataset = _create_dataset(
            rows, packet_tables, split, args, cache_dir, align_by_timestamps=True
        )
        sequences = sorted({sample.sequence for sample in dataset.samples})
        split_predictions = []
        split_targets = []
        evaluated[split] = 0
        calibration_records[split] = {}
        for sequence in sequences:
            indices = [
                index for index, sample in enumerate(dataset.samples)
                if sample.sequence == sequence
            ]
            indices.sort(key=lambda index: dataset.samples[index].timestamp_ns)
            calibration_count = int(np.ceil(
                len(indices) * args.calibration_fraction
            ))
            if calibration_count < 6 or calibration_count >= len(indices):
                raise ValueError(
                    f"Recording {sequence!r} in split {split!r} has {len(indices)} "
                    f"samples, giving {calibration_count} calibration samples; "
                    "direct GCC-PHAT requires at least six calibration samples "
                    "and at least one scored sample at the requested fraction."
                )

            delays = []
            targets = []
            delay_seconds = []
            for index in indices:
                audio, target = dataset[index]
                start = time.perf_counter()
                delays.append(gcc_phat_delays(
                    audio.numpy(),
                    args.sample_rate,
                    sound_speed=args.gcc_speed_of_sound,
                    frame_seconds=min(args.window_seconds, 0.2),
                ))
                delay_seconds.append(time.perf_counter() - start)
                targets.append(target.numpy())
            delays = np.asarray(delays, dtype=np.float64)
            targets = np.asarray(targets, dtype=np.float64)
            calibration = calibrate_array_to_leica(
                delays[:calibration_count],
                targets[:calibration_count],
                sound_speed=args.gcc_speed_of_sound,
            )
            if calibration is None:
                raise RuntimeError(
                    f"GCC-PHAT calibration returned no result for recording "
                    f"{sequence!r} in split {split!r}."
                )
            if not calibration["optimizer_success"]:
                raise ValueError(
                    f"GCC-PHAT calibration did not converge for recording "
                    f"{sequence!r} in split {split!r}: "
                    f"{calibration['optimizer_message']} "
                    f"(RMS delay residual "
                    f"{calibration['rms_delay_seconds'] * 1000.0:.3f} ms)."
                )
            rotation = calibration["rotation_array_to_leica"]
            translation = calibration["translation_array_to_leica_m"]
            previous_position = (
                (targets[calibration_count - 1] - translation) @ rotation
            )
            print(
                f"Calibrated {sequence} ({split}): "
                f"{calibration['calibration_sample_count']} samples, "
                f"RMS delay residual="
                f"{calibration['rms_delay_seconds'] * 1000.0:.3f} ms"
            )
            rejected_calibration_samples = (
                calibration_count - calibration["calibration_sample_count"]
            )
            if rejected_calibration_samples:
                print(
                    f"Warning: {rejected_calibration_samples} of "
                    f"{calibration_count} calibration candidates for {sequence} "
                    "had unusable GCC-PHAT delays."
                )
            calibration_warning = calibration["rms_delay_seconds"] > 0.001
            if calibration_warning:
                print(
                    f"Warning: {sequence} calibration residual exceeds 1 ms; "
                    "inspect its calibration diagnostics before trusting results."
                )
            sequence_predictions = []
            sequence_targets = []
            solver_nonconvergences = 0
            solver_rejections = 0
            rejection_examples = []
            max_solver_residual_m = 0.0
            for sample_index in range(calibration_count, len(indices)):
                sample_timestamp = dataset.samples[
                    indices[sample_index]
                ].timestamp_ns
                if not np.isfinite(delays[sample_index]).all():
                    solver_rejections += 1
                    if len(rejection_examples) < 5:
                        rejection_examples.append({
                            "timestamp_ns": sample_timestamp,
                            "reason": (
                                "one or more pairwise delays were unavailable"
                            ),
                        })
                    inference_seconds.append(delay_seconds[sample_index])
                    continue
                start = time.perf_counter()
                try:
                    local_position, solver_info = localize_tdoa(
                        delays[sample_index],
                        calibration["channel_time_offsets_seconds"],
                        calibration["channel_to_cad_mic_order"],
                        sound_speed=args.gcc_speed_of_sound,
                        initial_position=previous_position,
                        source_side=calibration["source_side"],
                        return_info=True,
                    )
                except TdoaResidualError as exc:
                    solver_rejections += 1
                    if len(rejection_examples) < 5:
                        rejection_examples.append({
                            "timestamp_ns": sample_timestamp,
                            "reason": str(exc),
                        })
                    inference_seconds.append(
                        time.perf_counter() - start + delay_seconds[sample_index]
                    )
                    continue
                inference_seconds.append(
                    time.perf_counter() - start + delay_seconds[sample_index]
                )
                if not solver_info["optimizer_success"]:
                    solver_nonconvergences += 1
                max_solver_residual_m = max(
                    max_solver_residual_m, solver_info["residual_rms_m"]
                )
                previous_position = local_position
                sequence_predictions.append(local_position @ rotation.T + translation)
                sequence_targets.append(targets[sample_index])

            calibration_records[split][sequence] = {
                "calibration_candidate_samples": calibration_count,
                "calibration_samples": calibration["calibration_sample_count"],
                "rejected_calibration_samples": rejected_calibration_samples,
                "evaluation_candidate_samples": len(indices) - calibration_count,
                "scored_samples": len(sequence_predictions),
                "rejected_samples": solver_rejections,
                "rejection_examples": rejection_examples,
                "channel_to_cad_mic_order": list(
                    calibration["channel_to_cad_mic_order"]
                ),
                "channel_time_offsets_seconds": (
                    calibration["channel_time_offsets_seconds"].tolist()
                ),
                "rotation_array_to_leica": rotation.tolist(),
                "translation_array_to_leica_m": translation.tolist(),
                "source_side": calibration["source_side"],
                "calibration_rms_delay_seconds": calibration["rms_delay_seconds"],
                "calibration_warning": calibration_warning,
                "calibration_optimizer_success": calibration["optimizer_success"],
                "calibration_optimizer_message": calibration["optimizer_message"],
                "calibration_optimizer_evaluations": (
                    calibration["optimizer_evaluations"]
                ),
                "localization_solver_nonconvergences": solver_nonconvergences,
                "max_localization_residual_rms_m": max_solver_residual_m,
            }
            if solver_nonconvergences:
                print(
                    f"Warning: {solver_nonconvergences} localization fits for "
                    f"{sequence} ({split}) reached the iteration limit; their "
                    "finite solutions were retained because residuals met the "
                    "accepted threshold."
                )
            if solver_rejections:
                print(
                    f"Warning: rejected {solver_rejections} of "
                    f"{len(indices) - calibration_count} candidate samples for "
                    f"{sequence} ({split}) because GCC-PHAT delays or localization "
                    "residuals failed quality checks."
                )
            split_predictions.extend(sequence_predictions)
            split_targets.extend(sequence_targets)
        evaluated[split] = len(split_targets)
        if split == args.test_split:
            all_test_predictions = split_predictions
            all_test_targets = split_targets

    if not all_test_predictions:
        raise ValueError("No held-out test samples remain after calibration.")
    predictions = np.asarray(all_test_predictions, dtype=np.float64)
    targets = np.asarray(all_test_targets, dtype=np.float64)
    metrics = localization_metrics(predictions, targets)
    latency_ms = 1000.0 * float(np.mean(inference_seconds))
    total_rejected = sum(
        recording["rejected_samples"]
        for split_records in calibration_records.values()
        for recording in split_records.values()
    )
    has_calibration_warning = any(
        recording["calibration_warning"]
        or recording["rejected_calibration_samples"] > 0
        for split_records in calibration_records.values()
        for recording in split_records.values()
    )
    config = vars(args).copy()
    config.update({
        "device_used": "cpu",
        "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": args.sample_rate,
        "modality": "acoustic",
        "validation_sequences": args.val,
        "test_sequences": args.test,
        "sequence_split_sample_counts": counts,
        "model_input_channels": 4,
        "optimizer": "none",
        "loss_function": "GCC-PHAT TDOA multilateration",
        "results_csv": str(results_csv),
        "calibration_path": str(calibration_path.resolve()),
        "calibration_policy": (
            "First calibration_fraction of each validation/test recording; "
            "calibration samples are excluded from metrics."
        ),
    })
    calibration_path.write_text(
        json.dumps(calibration_records, indent=2), encoding="utf-8"
    )
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    row = {
        "experiment_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "completed_with_warnings"
            if total_rejected or has_calibration_warning
            else "completed"
        ),
        "model_name": args.model,
        "representation": args.representation,
        "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": args.sample_rate,
        "window_seconds": args.window_seconds,
        **_hardware_info(torch.device("cpu")),
        "epochs": 0,
        "best_epoch": 0,
        "learning_rate": "",
        "batch_size": "",
        "optimizer": "none",
        "weight_decay": "",
        "loss_function": "GCC-PHAT TDOA multilateration",
        "random_seed": args.seed,
        "dataset_name": "MMAUD",
        "dataset_version": args.dataset_version,
        "modality": "acoustic",
        "train_split": args.train_split,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "coordinate_frame": args.coordinate_frame,
        "coordinate_unit": args.coordinate_unit,
        "total_parameters": 0,
        "trainable_parameters": 0,
        "training_time_seconds": 0.0,
        "inference_latency_ms": round(latency_ms, 4),
        "inference_fps": round(1000.0 / latency_ms, 4) if latency_ms else "",
        "peak_gpu_memory_allocated_gb": "",
        "peak_gpu_memory_reserved_gb": "",
        **metrics,
        "train_samples": 0,
        "val_samples": evaluated[args.val_split],
        "test_samples": evaluated[args.test_split],
        "config_path": str(config_path.resolve()),
        "checkpoint_path": "",
        "notes": (
            f"{args.notes}; per-recording initial {args.calibration_fraction:.0%} "
            "calibration excluded from metrics; "
            f"{total_rejected} low-quality samples rejected"
        ).strip("; "),
    }
    _append_csv(results_csv, row)
    print("\nHeld-out test metrics (meters; calibration samples excluded):")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")
    print(f"\nCalibration details: {calibration_path.resolve()}")
    print(f"CSV row appended to: {results_csv.resolve()}")
    return row


def _collect_sklearn_features(model, dataset):
    features = []
    targets = []
    for index in range(len(dataset)):
        audio, target = dataset[index]
        features.append(model.extract_features(audio.unsqueeze(0))[0])
        targets.append(target.numpy())
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def run_sklearn_experiment(args, model_factory=create_acoustic_model):
    set_seed(args.seed)
    device = torch.device("cpu")
    optimizer_name, loss_name = _SKLEARN_TRAINING_META[args.model]
    rows, counts, packet_tables = build_acoustic_rows(
        args.data_root,
        args.val,
        args.test,
        max_sync_delta_ms=args.max_sync_delta_ms,
        window_seconds=args.window_seconds,
        max_audio_gap_ms=args.max_audio_gap_ms,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
    )
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "audio_cache"
    train_ds = _create_dataset(rows, packet_tables, args.train_split, args, cache_dir)
    val_ds = _create_dataset(rows, packet_tables, args.val_split, args, cache_dir)
    test_ds = _create_dataset(rows, packet_tables, args.test_split, args, cache_dir)

    train_targets = np.asarray(
        [sample.target for sample in train_ds.samples], dtype=np.float32
    )
    mean_np, std_np = coordinate_statistics(train_targets)
    model_kwargs = {
        "representation": args.representation,
        "sample_rate": args.sample_rate,
        "n_fft": args.n_fft,
        "hop_length": args.hop_length,
        "n_mels": args.n_mels,
        "n_mfcc": args.n_mfcc,
        "wave_patch_ms": args.wave_patch_ms,
        "spatial_max_lag_ms": args.spatial_max_lag_ms,
        "hidden_size": args.hidden_size,
        "n_estimators": args.n_estimators,
        "random_state": args.seed,
    }
    model = model_factory(args.model, **model_kwargs).to(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = (
        Path(args.results_csv)
        if args.results_csv
        else _default_results_csv(args.model, args.representation, args.test)
    )
    run_id = (
        f"{args.model}_{args.representation}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    checkpoint_path = output_dir / f"{run_id}_best.pt"
    config_path = output_dir / f"{run_id}_config.json"
    config = vars(args).copy()
    config.update({
        "device_used": "cpu",
        "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": args.sample_rate,
        "coordinate_mean_train_only": mean_np.tolist(),
        "coordinate_std_train_only": std_np.tolist(),
        "optimizer": optimizer_name,
        "loss_function": loss_name,
        "modality": "acoustic",
        "validation_sequences": args.val,
        "test_sequences": args.test,
        "sequence_split_sample_counts": counts,
        "model_input_channels": 4,
        "results_csv": str(results_csv),
    })
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    start_training = time.perf_counter()
    train_x, train_y = _collect_sklearn_features(model, train_ds)
    train_y_norm = (train_y - mean_np) / std_np
    model.fit(train_x, train_y_norm)
    val_x, val_y = _collect_sklearn_features(model, val_ds)
    val_pred = model.predict_numpy(val_x) * std_np + mean_np
    val_metrics = localization_metrics(val_pred, val_y)
    training_time = time.perf_counter() - start_training
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_name": args.model,
        "representation": args.representation,
        "coordinate_mean": mean_np.tolist(),
        "coordinate_std": std_np.tolist(),
        "config": config,
        "val_metrics": val_metrics,
    }, checkpoint_path)

    test_x, test_y = _collect_sklearn_features(model, test_ds)
    start_infer = time.perf_counter()
    test_pred = model.predict_numpy(test_x) * std_np + mean_np
    latency_ms = 1000.0 * (time.perf_counter() - start_infer) / max(len(test_ds), 1)
    metrics = localization_metrics(test_pred, test_y)
    row = {
        "experiment_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "model_name": args.model,
        "representation": args.representation,
        "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": args.sample_rate,
        "window_seconds": args.window_seconds,
        **_hardware_info(device),
        "epochs": 1,
        "best_epoch": 1,
        "learning_rate": "",
        "batch_size": args.batch_size,
        "optimizer": optimizer_name,
        "weight_decay": "",
        "loss_function": loss_name,
        "random_seed": args.seed,
        "dataset_name": "MMAUD",
        "dataset_version": args.dataset_version,
        "modality": "acoustic",
        "train_split": args.train_split,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "coordinate_frame": args.coordinate_frame,
        "coordinate_unit": args.coordinate_unit,
        "total_parameters": 0,
        "trainable_parameters": 0,
        "training_time_seconds": round(training_time, 4),
        "inference_latency_ms": round(latency_ms, 4),
        "inference_fps": round(1000.0 / latency_ms, 4) if latency_ms else "",
        "peak_gpu_memory_allocated_gb": "",
        "peak_gpu_memory_reserved_gb": "",
        **metrics,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "config_path": str(config_path.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "notes": args.notes,
    }
    _append_csv(results_csv, row)
    print("\nHeld-out test metrics (meters):")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")
    print(f"\nCSV row appended to: {results_csv.resolve()}")
    print(f"Best checkpoint: {checkpoint_path.resolve()}")
    return row


def run_experiment(args, model_factory=create_acoustic_model):
    if args.model == "gcc-phat":
        return run_gcc_phat_experiment(args)
    if args.model in SKLEARN_MODEL_NAMES:
        return run_sklearn_experiment(args, model_factory=model_factory)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive.")
    set_seed(args.seed)
    device = choose_device(args.device)
    rows, counts, packet_tables = build_acoustic_rows(
        args.data_root,
        args.val,
        args.test,
        max_sync_delta_ms=args.max_sync_delta_ms,
        window_seconds=args.window_seconds,
        max_audio_gap_ms=args.max_audio_gap_ms,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
    )

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "audio_cache"
    train_ds = _create_dataset(
        rows, packet_tables, args.train_split, args, cache_dir
    )
    val_ds = _create_dataset(
        rows, packet_tables, args.val_split, args, cache_dir
    )
    train_loader = _make_loader(
        train_ds, args.batch_size, True, args.num_workers, device
    )
    val_loader = _make_loader(
        val_ds, args.batch_size, False, args.num_workers, device
    )

    train_targets = np.asarray(
        [sample.target for sample in train_ds.samples], dtype=np.float32
    )
    mean_np, std_np = coordinate_statistics(train_targets)
    coord_mean = torch.tensor(mean_np, dtype=torch.float32, device=device)
    coord_std = torch.tensor(std_np, dtype=torch.float32, device=device)
    model_kwargs = {
        "representation": args.representation,
        "sample_rate": args.sample_rate,
        "n_fft": args.n_fft,
        "hop_length": args.hop_length,
        "n_mels": args.n_mels,
        "n_mfcc": args.n_mfcc,
        "wave_patch_ms": args.wave_patch_ms,
        "spatial_max_lag_ms": args.spatial_max_lag_ms,
        "hidden_size": args.hidden_size,
        "embed_dim": args.embed_dim,
        "num_levels": args.lstm_layers,
        "pretrained": args.pretrained,
    }
    model = model_factory(args.model, **model_kwargs).to(device)
    if args.model == "bilstm" and hasattr(model, "fit_mfcc_norm"):
        model.fit_mfcc_norm(train_loader, device)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.SmoothL1Loss()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = (
        Path(args.results_csv)
        if args.results_csv
        else _default_results_csv(args.model, args.representation, args.test)
    )
    run_id = (
        f"{args.model}_{args.representation}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    checkpoint_path = output_dir / f"{run_id}_best.pt"
    config_path = output_dir / f"{run_id}_config.json"
    config = vars(args).copy()
    config.update({
        "device_used": str(device),
        "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": args.sample_rate,
        "coordinate_mean_train_only": mean_np.tolist(),
        "coordinate_std_train_only": std_np.tolist(),
        "optimizer": "AdamW",
        "loss_function": "SmoothL1Loss",
        "modality": "acoustic",
        "validation_sequences": args.val,
        "test_sequences": args.test,
        "sequence_split_sample_counts": counts,
        "model_input_channels": 4,
        "audio_decode": "MPEG-1 Layer III to mono per mic, then resampled",
        "results_csv": str(results_csv),
    })
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    early_stopping = _EarlyStopping(args.early_stopping_patience)
    best_epoch = 0
    epochs_completed = 0
    start_training = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epochs_completed = epoch
        train_loss = _run_epoch(
            model, train_loader, optimizer, criterion, device, coord_mean, coord_std
        )
        val_loss = _run_epoch(
            model, val_loader, None, criterion, device, coord_mean, coord_std
        )
        print(
            f"Epoch {epoch:03d}/{args.epochs}: "
            f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}"
        )
        improved, should_stop = early_stopping.update(val_loss)
        if improved:
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": args.model,
                "representation": args.representation,
                "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
                "target_sample_rate": args.sample_rate,
                "coordinate_mean": mean_np.tolist(),
                "coordinate_std": std_np.tolist(),
                "config": config,
            }, checkpoint_path)
        if should_stop:
            print(
                f"Early stopping after {epoch} epochs: validation loss did not "
                f"improve for {args.early_stopping_patience} consecutive epochs. "
                f"Best epoch: {best_epoch} (val_loss={early_stopping.best_loss:.6f})."
            )
            break
    training_time = time.perf_counter() - start_training

    # Free AdamW state and train/val loaders before test inference. After long
    # runs the allocator is fragmented and pin_memory + a full test batch can
    # OOM even though per-epoch validation succeeded. Keep the restored best
    # weights on the training device (GPU when used).
    _release_cuda_memory(optimizer, train_loader, val_loader, criterion)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    model.to(device)
    del saved
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_ds = _create_dataset(
        rows, packet_tables, args.test_split, args, cache_dir
    )
    # Prefer a smaller eval batch under memory pressure; fall back to 1.
    eval_batch_size = max(1, min(args.batch_size, 8))
    test_loader = _make_loader(
        test_ds, eval_batch_size, False, args.num_workers, device
    )
    try:
        predictions, targets = _predict(
            model, test_loader, device, coord_mean, coord_std
        )
    except Exception as exc:
        message = str(exc).lower()
        is_cuda_oom = device.type == "cuda" and (
            "out of memory" in message or "cudaerrormemoryallocation" in message
        )
        if not is_cuda_oom:
            raise
        print(
            "Warning: CUDA OOM during test evaluation with "
            f"batch_size={eval_batch_size}; retrying with batch_size=1."
        )
        _release_cuda_memory(test_loader)
        test_loader = DataLoader(
            test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
        predictions, targets = _predict(
            model, test_loader, device, coord_mean, coord_std
        )
    metrics = localization_metrics(predictions, targets)
    latency_ms = _measure_latency(model, test_ds, device)
    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    else:
        peak_alloc = peak_reserved = ""

    row = {
        "experiment_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "model_name": args.model,
        "representation": args.representation,
        "encoded_audio_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": args.sample_rate,
        "window_seconds": args.window_seconds,
        **_hardware_info(device),
        "epochs": epochs_completed,
        "best_epoch": best_epoch,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "weight_decay": args.weight_decay,
        "loss_function": "SmoothL1Loss",
        "random_seed": args.seed,
        "dataset_name": "MMAUD",
        "dataset_version": args.dataset_version,
        "modality": "acoustic",
        "train_split": args.train_split,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "coordinate_frame": args.coordinate_frame,
        "coordinate_unit": args.coordinate_unit,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "training_time_seconds": round(training_time, 4),
        "inference_latency_ms": round(latency_ms, 4),
        "inference_fps": round(1000.0 / latency_ms, 4),
        "peak_gpu_memory_allocated_gb": (
            round(peak_alloc, 4) if peak_alloc != "" else ""
        ),
        "peak_gpu_memory_reserved_gb": (
            round(peak_reserved, 4) if peak_reserved != "" else ""
        ),
        **metrics,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "config_path": str(config_path.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "notes": args.notes,
    }
    _append_csv(results_csv, row)
    print("\nHeld-out test metrics (meters):")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")
    print(f"\nCSV row appended to: {results_csv.resolve()}")
    print(f"Best checkpoint: {checkpoint_path.resolve()}")
    return row


def main(argv=None):
    args = parse_args(argv)
    run_experiment(args)


if __name__ == "__main__":
    main()
