import array
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from acoustic_train import _EarlyStopping, parse_args, run_experiment
from mmaud3d.acoustic_data import (
    AcousticWindowDataset,
    build_acoustic_rows,
    parse_mp3_frame_header,
)
from mmaud3d.acoustic_models import (
    AudioRepresentation,
    BiLSTMAcousticRegressor,
    create_acoustic_model,
)
from mmaud3d.acoustic_table_models import MODEL_DEFAULT_REPR, TABLE_MODEL_NAMES
from mmaud3d.gcc_phat_localizer import (
    _BASE_MIC_POSITIONS,
    _MIC_PAIRS,
    TdoaResidualError,
    calibrate_array_to_leica,
    gcc_phat_delays,
    localize_tdoa,
)


def _mp3_frame():
    payload = bytearray(336)
    payload[:4] = bytes((0xFF, 0xFB, 0x84, 0x64))
    return bytes(payload)


def _add_sequence(
    root,
    name,
    timestamp_ns,
    packet_timestamp_offsets=None,
    label_timestamp_offset_ns=0,
):
    sequence_dir = root / name
    for mic_index in range(1, 5):
        sensor_dir = sequence_dir / f"audio{mic_index}_audio"
        decoded_dir = sensor_dir / "decoded"
        decoded_dir.mkdir(parents=True)
        packet_path = decoded_dir / "00000000_sample.npy"
        np.save(packet_path, np.frombuffer(_mp3_frame(), dtype=np.uint8))
        with (sensor_dir / "timestamps.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=("timestamp_ns", "decoded_file"))
            writer.writeheader()
            writer.writerow({
                "timestamp_ns": timestamp_ns + (
                    packet_timestamp_offsets[mic_index - 1]
                    if packet_timestamp_offsets is not None
                    else 0
                ),
                "decoded_file": f"audio{mic_index}_audio/decoded/{packet_path.name}",
            })

    relative_dir = root / f"2023-08-24-11-47-30_{name.lower()}" / "leica_point_relative"
    decoded_dir = relative_dir / "decoded"
    decoded_dir.mkdir(parents=True)
    annotation_name = "00000000_sample.json"
    (decoded_dir / annotation_name).write_text(
        json.dumps({"annotation": {"point": {"x": 1.0, "y": 2.0, "z": 3.0}}}),
        encoding="utf-8",
    )
    with (relative_dir / "timestamps.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=("timestamp_ns", "decoded_file"))
        writer.writeheader()
        writer.writerow({
            "timestamp_ns": timestamp_ns + label_timestamp_offset_ns,
            "decoded_file": f"decoded/{annotation_name}",
        })


def test_mp3_header_reports_encoded_rate_and_frame_length():
    header = parse_mp3_frame_header(_mp3_frame())

    assert header["sample_rate"] == 48_000
    assert header["frame_length"] == 336
    assert header["samples_per_frame"] == 1_152
    assert header["channels"] == 2


def test_mp3_header_rejects_non_mpeg_payload():
    with pytest.raises(ValueError, match="MPEG audio frame"):
        parse_mp3_frame_header(b"not audio")


def test_parse_args_selects_representation_and_defaults_to_gcc_phat():
    args = parse_args([
        "--model", "1dcnn", "--val", "Avata", "--test", "Mavic3"
    ])
    assert args.representation == "gcc-phat"
    assert args.window_seconds == 1.0
    assert args.max_sync_delta_ms == 100.0
    assert args.learning_rate == 1e-4

    args = parse_args([
        "--model", "1dcnn", "--val", "Avata", "--test", "Mavic3",
        "--lr", "0.00001",
    ])
    assert args.learning_rate == 1e-5

    args = parse_args([
        "--model", "1dcnn", "--val", "Avata", "--test", "Mavic3",
        "--learning-rate", "0.00002",
    ])
    assert args.learning_rate == 2e-5

    args = parse_args([
        "--model", "lstm", "--repr", "mfcc",
        "--val", "Avata", "--test", "Mavic3",
    ])
    assert args.representation == "mfcc"

    bilstm_args = parse_args([
        "--model", "bilstm",
        "--val", "Avata", "--test", "Mavic3",
    ])
    assert bilstm_args.representation == "mfcc"
    assert bilstm_args.window_seconds == 0.5
    assert bilstm_args.n_fft == 2_048
    assert bilstm_args.hop_length == 512
    assert bilstm_args.n_mels == 128
    assert bilstm_args.lstm_layers == 8
    assert bilstm_args.embed_dim == 256

    direct_args = parse_args([
        "--model", "gcc-phat",
        "--val", "Avata",
        "--test", "Mavic3",
        "--calibration-fraction", "0.3",
    ])
    assert direct_args.representation == "gcc-phat"
    assert direct_args.calibration_fraction == 0.3
    assert direct_args.window_seconds == 0.2
    assert direct_args.max_sync_delta_ms == 20.0


@pytest.mark.parametrize("learning_rate", ["0", "-0.1", "nan", "inf"])
def test_parse_args_rejects_non_positive_or_non_finite_learning_rate(learning_rate):
    with pytest.raises(SystemExit):
        parse_args([
            "--model", "1dcnn", "--val", "Avata", "--test", "Mavic3",
            "--lr", learning_rate,
        ])


def test_gcc_phat_recovers_pairwise_delays_for_known_arrivals():
    sample_rate = 8_000
    random = np.random.default_rng(42)
    source = random.normal(size=8_000)
    distances = np.linalg.norm(
        np.asarray([2.0, 3.0, 5.0])[None, :] - _BASE_MIC_POSITIONS, axis=1
    )
    arrival_samples = np.rint(
        (distances - distances.min()) / 343.0 * sample_rate
    ).astype(int)
    audio = np.zeros((4, len(source)), dtype=np.float64)
    for channel, delay in enumerate(arrival_samples):
        audio[channel, delay:] = source[:len(source) - delay]

    measured = gcc_phat_delays(audio, sample_rate)
    expected = np.asarray([
        (distances[first] - distances[second]) / 343.0
        for first, second in _MIC_PAIRS
    ])

    assert np.allclose(measured, expected, atol=2.0 / sample_rate)


def test_direct_multilateration_recovers_source_position():
    source = np.asarray([2.0, 3.0, 5.0])
    distances = np.linalg.norm(source[None, :] - _BASE_MIC_POSITIONS, axis=1)
    delays = np.asarray([
        (distances[first] - distances[second]) / 343.0
        for first, second in _MIC_PAIRS
    ])

    position = localize_tdoa(delays, np.zeros(4), tuple(range(4)))

    assert np.allclose(position, source, atol=0.05)


def test_direct_multilateration_tracks_from_previous_position():
    source = np.asarray([2.0, 3.0, 5.0])
    distances = np.linalg.norm(source[None, :] - _BASE_MIC_POSITIONS, axis=1)
    delays = np.asarray([
        (distances[first] - distances[second]) / 343.0
        for first, second in _MIC_PAIRS
    ])

    position = localize_tdoa(
        delays,
        np.zeros(4),
        tuple(range(4)),
        initial_position=np.asarray([1.5, 2.8, 4.7]),
    )

    assert np.linalg.norm(position - source) < 0.5


def test_recording_calibration_and_direct_localization_recover_world_positions():
    from scipy.spatial.transform import Rotation

    random = np.random.default_rng(7)
    targets = np.column_stack((
        random.uniform(1.0, 6.0, 40),
        random.uniform(4.0, 22.0, 40),
        random.uniform(2.0, 15.0, 40),
    ))
    rotation = Rotation.from_euler("zyx", [0.18, -0.05, 0.04]).as_matrix()
    translation = np.asarray([0.2, -0.1, 0.3])
    microphones = _BASE_MIC_POSITIONS @ rotation.T + translation
    channel_offsets = np.asarray([0.0002, -0.0001, 0.0003, -0.0004])
    channel_offsets -= channel_offsets.mean()
    delays = []
    for target in targets:
        distances = np.linalg.norm(target[None, :] - microphones, axis=1)
        delays.append([
            (distances[first] - distances[second]) / 343.0
            + channel_offsets[first] - channel_offsets[second]
            for first, second in _MIC_PAIRS
        ])

    calibration = calibrate_array_to_leica(
        np.asarray(delays[:8]), targets[:8]
    )
    rotation = calibration["rotation_array_to_leica"]
    translation = calibration["translation_array_to_leica_m"]
    predictions = []
    for delay in delays[8:]:
        local_position = localize_tdoa(
            delay,
            calibration["channel_time_offsets_seconds"],
            calibration["channel_to_cad_mic_order"],
            source_side=calibration["source_side"],
        )
        predictions.append(local_position @ rotation.T + translation)
    predictions = np.asarray(predictions)

    assert calibration["calibration_sample_count"] == 8
    assert calibration["rms_delay_seconds"] < 1e-6
    assert np.allclose(predictions, targets[8:], atol=0.01)


def test_timestamp_aligned_dataset_uses_common_packet_time(monkeypatch, tmp_path):
    timestamp_ns = 1_692_848_852_000_000_000
    _add_sequence(tmp_path, "Avata", timestamp_ns)
    _add_sequence(tmp_path, "M300", timestamp_ns)
    _add_sequence(
        tmp_path,
        "Mavic3",
        timestamp_ns,
        packet_timestamp_offsets=(0, -10_000_000, 0, 0),
        label_timestamp_offset_ns=20_000_000,
    )
    rows, _, packet_tables = build_acoustic_rows(
        tmp_path, "Avata", "M300", window_seconds=0.01
    )
    monkeypatch.setattr(
        "mmaud3d.acoustic_data.miniaudio.decode",
        lambda *args, **kwargs: SimpleNamespace(
            samples=array.array("f", range(1_000))
        ),
    )
    dataset = AcousticWindowDataset(
        rows,
        packet_tables,
        "train",
        tmp_path / "cache",
        sample_rate=1_000,
        window_seconds=0.01,
        align_by_timestamps=True,
    )

    audio, _ = dataset[0]

    assert audio[0, 0].item() == pytest.approx(10.0)
    assert audio[1, 0].item() == pytest.approx(20.0)


def test_direct_model_uses_initial_fraction_for_calibration_only(monkeypatch, tmp_path):
    class FakeDataset:
        def __init__(self, split):
            self.samples = [
                SimpleNamespace(
                    sequence=split,
                    timestamp_ns=index,
                    target=(1.0, 2.0, 3.0),
                )
                for index in range(40)
            ]

        def __getitem__(self, index):
            return torch.zeros(4, 100), torch.tensor(self.samples[index].target)

    datasets = {
        "val": FakeDataset("val"),
        "test": FakeDataset("test"),
    }
    calibration_targets = []
    monkeypatch.setattr(
        "acoustic_train.build_acoustic_rows",
        lambda *args, **kwargs: ([], {}, {}),
    )
    monkeypatch.setattr(
        "acoustic_train._create_dataset",
        lambda rows, packet_tables, split, args, cache_dir, **kwargs: datasets[split],
    )
    monkeypatch.setattr(
        "acoustic_train.gcc_phat_delays",
        lambda *args, **kwargs: np.zeros(6),
    )

    def fake_calibrate(delays, targets, sound_speed):
        calibration_targets.append(targets.copy())
        return {
            "rotation_array_to_leica": np.eye(3),
            "translation_array_to_leica_m": np.zeros(3),
            "channel_time_offsets_seconds": np.zeros(4),
            "channel_to_cad_mic_order": (0, 1, 2, 3),
            "rms_delay_seconds": 0.0,
            "calibration_sample_count": len(targets),
            "optimizer_success": True,
            "optimizer_message": "test fit converged",
            "optimizer_evaluations": 1,
            "source_side": 1,
        }

    monkeypatch.setattr("acoustic_train.calibrate_array_to_leica", fake_calibrate)
    localization_calls = 0

    def fake_localize(*args, **kwargs):
        nonlocal localization_calls
        localization_calls += 1
        if localization_calls == 1:
            raise TdoaResidualError("synthetic quality rejection")
        return (
            np.asarray([1.0, 2.0, 3.0]),
            {
                "optimizer_success": True,
                "residual_rms_m": 0.0,
            },
        )

    monkeypatch.setattr(
        "acoustic_train.localize_tdoa",
        fake_localize,
    )
    args = parse_args([
        "--model", "gcc-phat",
        "--val", "Avata",
        "--test", "M300",
        "--output-dir", str(tmp_path / "runs"),
        "--results-csv", str(tmp_path / "results.csv"),
    ])

    row = run_experiment(args, model_factory=lambda *args, **kwargs: pytest.fail(
        "Direct GCC-PHAT must not create or train a neural model."
    ))

    assert row["status"] == "completed_with_warnings"
    assert row["epochs"] == 0
    assert row["train_samples"] == 0
    assert row["val_samples"] == 31
    assert row["test_samples"] == 32
    assert row["checkpoint_path"] == ""
    assert [len(targets) for targets in calibration_targets] == [8, 8]
    saved_calibration = json.loads(Path(
        row["config_path"]
    ).with_name(Path(row["config_path"]).name.replace("_config.json", "_calibration.json"))
      .read_text(encoding="utf-8"))
    assert saved_calibration["val"]["val"]["calibration_samples"] == 8
    assert saved_calibration["val"]["val"]["rejected_samples"] == 1
    assert saved_calibration["val"]["val"]["scored_samples"] == 31
    assert saved_calibration["test"]["test"]["scored_samples"] == 32


@pytest.mark.parametrize("representation", ["wave", "stft", "mel", "mfcc", "gcc-phat"])
def test_audio_representations_return_finite_temporal_features(representation):
    transform = AudioRepresentation(
        representation,
        sample_rate=8_000,
        n_fft=128,
        hop_length=64,
        n_mels=16,
        n_mfcc=8,
        spatial_max_lag_ms=1.0,
    )
    features = transform(torch.randn(2, 4, 2_048))

    assert features.ndim == 3
    assert features.shape[0] == 2
    assert features.shape[1] > 1
    assert features.shape[2] == transform.output_size
    assert torch.isfinite(features).all()


@pytest.mark.parametrize("model_name", ["1dcnn", "lstm"])
@pytest.mark.parametrize("representation", ["wave", "stft", "mel", "mfcc", "gcc-phat"])
def test_acoustic_regressors_predict_xyz(model_name, representation):
    model = create_acoustic_model(
        model_name,
        representation=representation,
        sample_rate=8_000,
        n_fft=128,
        hop_length=64,
        n_mels=16,
        n_mfcc=8,
        spatial_max_lag_ms=1.0,
        hidden_size=16,
    )

    prediction = model(torch.randn(2, 4, 2_048))

    assert prediction.shape == (2, 3)
    assert torch.isfinite(prediction).all()


def test_bilstm_regressor_predicts_xyz_from_channel_mfcc():
    model = create_acoustic_model(
        "bilstm",
        sample_rate=8_000,
        n_fft=256,
        hop_length=128,
        n_mels=16,
        n_mfcc=8,
        hidden_size=16,
        embed_dim=32,
        num_levels=2,
    )
    assert isinstance(model, BiLSTMAcousticRegressor)

    audio = torch.randn(2, 4, 2_048)
    prediction = model(audio)

    assert prediction.shape == (2, 3)
    assert torch.isfinite(prediction).all()
    mfcc = model.mfcc(audio)
    assert mfcc.shape[:3] == (2, 4, 8)
    assert mfcc.shape[-1] == 1 + 2_048 // 128


@pytest.mark.parametrize("model_name", TABLE_MODEL_NAMES)
def test_parse_args_forces_table_model_representations(model_name):
    args = parse_args([
        "--model", model_name, "--val", "Avata", "--test", "Mavic3",
    ])
    assert args.representation == MODEL_DEFAULT_REPR[model_name]


@pytest.mark.parametrize(
    "model_name,extra",
    [
        ("soundnet", {}),
        ("wav2vec2", {"compact": True}),
        ("seldnet", {}),
        ("resnet", {}),
        ("panns", {}),
        ("ast", {"embed_dim": 32, "num_heads": 2, "num_layers": 1, "patch_size": 8}),
        ("mlp", {}),
    ],
)
def test_table_neural_encoders_predict_xyz(model_name, extra):
    model = create_acoustic_model(
        model_name,
        representation=MODEL_DEFAULT_REPR[model_name],
        sample_rate=8_000,
        n_fft=256,
        hop_length=128,
        n_mels=32,
        n_mfcc=8,
        spatial_max_lag_ms=1.0,
        hidden_size=32,
        **extra,
    )
    prediction = model(torch.randn(2, 4, 4_096))
    assert prediction.shape == (2, 3)
    assert torch.isfinite(prediction).all()


@pytest.mark.parametrize("model_name", ["svr", "rf"])
def test_sklearn_mfcc_encoders_fit_and_predict_xyz(model_name):
    model = create_acoustic_model(
        model_name,
        sample_rate=8_000,
        n_fft=256,
        hop_length=128,
        n_mels=32,
        n_mfcc=8,
        n_estimators=16,
        random_state=0,
    )
    features = np.random.randn(12, 64).astype(np.float32)
    targets = np.random.randn(12, 3).astype(np.float32)
    model.fit(features, targets)
    prediction = model.predict_numpy(features[:2])
    assert prediction.shape == (2, 3)
    assert np.isfinite(prediction).all()


def test_parse_args_rf_defaults_to_mfcc():
    args = parse_args(["--model", "rf", "--val", "Avata", "--test", "Mavic3"])
    assert args.representation == "mfcc"
    assert args.n_estimators == 200


def test_mamba_encoder_reports_optional_dependency_when_missing():
    if importlib.util.find_spec("mamba_ssm") is not None:
        pytest.skip("mamba-ssm is installed; this test targets the missing-extra path.")
    with pytest.raises(ImportError, match="mamba-ssm"):
        create_acoustic_model("mamba", representation="wave")


def test_build_acoustic_rows_and_decode_cache(monkeypatch, tmp_path):
    timestamp_ns = 1_692_848_852_000_000_000
    for name in ("Avata", "M300", "Mavic3"):
        _add_sequence(tmp_path, name, timestamp_ns)
    rows, counts, packet_tables = build_acoustic_rows(
        tmp_path, "Avata", "M300", window_seconds=0.001
    )

    assert counts == {"train": 1, "val": 1, "test": 1}
    assert len(rows) == 3
    train_sample = next(row for row in rows if row.split == "train")
    assert train_sample.sequence == "Mavic3"
    assert train_sample.target == (1.0, 2.0, 3.0)
    assert train_sample.packet_end_indices == (0, 0, 0, 0)

    monkeypatch.setattr(
        "mmaud3d.acoustic_data.miniaudio.decode",
        lambda *args, **kwargs: SimpleNamespace(
            samples=array.array("f", [0.25] * 1_000)
        ),
    )
    dataset = AcousticWindowDataset(
        rows,
        packet_tables,
        "train",
        tmp_path / "cache",
        sample_rate=41_800,
        window_seconds=0.001,
    )
    audio, target = dataset[0]

    assert audio.shape == (4, 42)
    assert torch.allclose(audio, torch.full((4, 42), 0.25))
    assert torch.equal(target, torch.tensor([1.0, 2.0, 3.0]))


def test_run_experiment_saves_best_model_and_heldout_metrics(monkeypatch, tmp_path):
    timestamp_ns = 1_692_848_852_000_000_000
    for name in ("Avata", "M300", "Mavic3"):
        _add_sequence(tmp_path, name, timestamp_ns)
    monkeypatch.setattr(
        "mmaud3d.acoustic_data.miniaudio.decode",
        lambda *args, **kwargs: SimpleNamespace(
            samples=array.array("f", [0.25] * 24)
        ),
    )

    class TinyRegressor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 3)

        def forward(self, audio):
            return self.projection(audio.mean(dim=-1))

    args = parse_args([
        "--model", "1dcnn", "--repr", "wave",
        "--data-root", str(tmp_path),
        "--val", "Avata", "--test", "M300",
        "--window-seconds", "0.001", "--sample-rate", "1000",
        "--epochs", "1", "--batch-size", "1",
        "--output-dir", str(tmp_path / "runs"),
        "--results-csv", str(tmp_path / "results.csv"),
        "--device", "cpu",
    ])
    row = run_experiment(args, model_factory=lambda *unused, **kwargs: TinyRegressor())

    assert row["status"] == "completed"
    assert row["representation"] == "wave"
    assert row["train_samples"] == row["val_samples"] == row["test_samples"] == 1
    assert Path(row["checkpoint_path"]).is_file()
    with (tmp_path / "results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["representation"] == "wave"


def test_early_stopping_waits_for_patience_and_resets():
    stopping = _EarlyStopping(patience=2)

    assert stopping.update(0.5) == (True, False)
    assert stopping.update(0.4) == (True, False)
    assert stopping.update(0.41) == (False, False)
    assert stopping.update(0.39) == (True, False)
    assert stopping.update(0.391) == (False, False)
    assert stopping.update(0.392) == (False, True)
