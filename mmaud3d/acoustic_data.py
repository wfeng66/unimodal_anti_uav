import csv
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import miniaudio
import numpy as np
import torch
from torch.utils.data import Dataset


MP3_SAMPLE_RATE = 48_000
MP3_SAMPLES_PER_FRAME = 1_152
MIC_COUNT = 4
MIC_NAMES = tuple(f"audio{index}" for index in range(1, MIC_COUNT + 1))

_MPEG1_LAYER3_BITRATES_KBPS = (
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
)
_MPEG1_SAMPLE_RATES = (44_100, 48_000, 32_000, 0)


@dataclass(frozen=True)
class AudioPacket:
    timestamp_ns: int
    path: Path
    index_path: Path


@dataclass(frozen=True)
class AcousticSampleIndex:
    sequence: str
    split: str
    timestamp_ns: int
    packet_end_indices: tuple
    target: tuple


def _sequence_key(name):
    key = "".join(char.lower() for char in name if char.isalnum())
    if key in ("pham4", "phantom4"):
        return "phantom4"
    return key


def _parse_sequence_names(value, option):
    names = [_sequence_key(item.strip()) for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError(f"{option} must contain at least one recording name.")
    if len(set(names)) != len(names):
        raise ValueError(f"{option} contains duplicate recording names.")
    return set(names)


def _resolve_data_root(data_root):
    raw_path = os.fspath(data_root)
    is_windows_drive_path = (
        len(raw_path) >= 3 and raw_path[1] == ":" and raw_path[2] in "\\/"
    )
    if os.name != "nt" and is_windows_drive_path:
        return Path("/mnt") / raw_path[0].lower() / raw_path[3:].replace("\\", "/")
    return Path(raw_path).expanduser()


def parse_mp3_frame_header(payload):
    if len(payload) < 4 or payload[0] != 0xFF or payload[1] & 0xE0 != 0xE0:
        raise ValueError("Audio payload does not start with an MPEG audio frame.")

    version_id = (payload[1] >> 3) & 0x03
    layer_id = (payload[1] >> 1) & 0x03
    if version_id != 0x03 or layer_id != 0x01:
        raise ValueError("Expected an MPEG-1 Layer III audio frame.")

    bitrate_index = (payload[2] >> 4) & 0x0F
    sample_rate_index = (payload[2] >> 2) & 0x03
    bitrate_kbps = _MPEG1_LAYER3_BITRATES_KBPS[bitrate_index]
    sample_rate = _MPEG1_SAMPLE_RATES[sample_rate_index]
    if not bitrate_kbps or not sample_rate:
        raise ValueError("MP3 frame has a reserved or free-format header.")

    padding = (payload[2] >> 1) & 0x01
    frame_length = (144_000 * bitrate_kbps // sample_rate) + padding
    channel_mode = (payload[3] >> 6) & 0x03
    channels = 1 if channel_mode == 0x03 else 2
    return {
        "bitrate_kbps": bitrate_kbps,
        "sample_rate": sample_rate,
        "frame_length": frame_length,
        "samples_per_frame": MP3_SAMPLES_PER_FRAME,
        "channels": channels,
    }


def _read_audio_packets(sequence_dir, mic_name):
    sensor_dir = sequence_dir / f"{mic_name}_audio"
    timestamps_path = sensor_dir / "timestamps.csv"
    if not timestamps_path.is_file():
        raise FileNotFoundError(f"Missing audio timestamp index: {timestamps_path}")

    with timestamps_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"timestamp_ns", "decoded_file"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"{timestamps_path} must contain timestamp_ns and decoded_file columns."
            )
        packets = []
        for line_number, row in enumerate(reader, start=2):
            try:
                timestamp_ns = int(row["timestamp_ns"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid timestamp_ns at {timestamps_path}:{line_number}."
                ) from exc
            decoded_file = (row["decoded_file"] or "").strip()
            if not decoded_file:
                raise ValueError(
                    f"Missing decoded_file at {timestamps_path}:{line_number}."
                )
            relative_path = Path(decoded_file)
            if relative_path.is_absolute():
                path = relative_path
            elif relative_path.parts and relative_path.parts[0] == sensor_dir.name:
                path = sequence_dir / relative_path
            elif relative_path.parts and relative_path.parts[0] == "decoded":
                path = sensor_dir / relative_path
            else:
                path = sensor_dir / "decoded" / relative_path
            packets.append(AudioPacket(timestamp_ns, path, timestamps_path))

    packets.sort(key=lambda packet: packet.timestamp_ns)
    if not packets:
        raise ValueError(f"No audio packets listed in {timestamps_path}.")
    return packets


def _read_leica_relative_points(sequence_dir):
    sequence_key = _sequence_key(sequence_dir.name.rsplit("_", 1)[-1])
    relative_dir = None
    for candidate in sequence_dir.parent.iterdir():
        if not candidate.is_dir():
            continue
        if _sequence_key(candidate.name.rsplit("_", 1)[-1]) == sequence_key:
            if (candidate / "leica_point_relative" / "timestamps.csv").is_file():
                if relative_dir is not None:
                    raise ValueError(
                        f"Multiple relative-Leica folders match {sequence_dir.name!r}."
                    )
                relative_dir = candidate / "leica_point_relative"
    if relative_dir is None:
        raise FileNotFoundError(
            f"No relative-Leica folder found for recording {sequence_dir.name!r}."
        )

    timestamps_path = relative_dir / "timestamps.csv"
    with timestamps_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"timestamp_ns", "decoded_file"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"{timestamps_path} must contain timestamp_ns and decoded_file columns."
            )
        indexed_files = []
        for line_number, row in enumerate(reader, start=2):
            try:
                timestamp_ns = int(row["timestamp_ns"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid timestamp_ns at {timestamps_path}:{line_number}."
                ) from exc
            decoded_file = (row["decoded_file"] or "").strip()
            if not decoded_file:
                raise ValueError(
                    f"Missing decoded_file at {timestamps_path}:{line_number}."
                )
            point_path = relative_dir / decoded_file
            if not point_path.is_file():
                point_path = relative_dir / "decoded" / Path(decoded_file).name
            if not point_path.is_file():
                raise FileNotFoundError(
                    f"Leica annotation listed at {timestamps_path}:{line_number} "
                    f"does not exist: {point_path}"
                )
            indexed_files.append((timestamp_ns, point_path))

    indexed_files.sort(key=lambda item: item[0])
    if not indexed_files:
        raise ValueError(f"No relative-Leica annotations found in {timestamps_path}.")

    points = []
    for timestamp_ns, point_path in indexed_files:
        with point_path.open(encoding="utf-8") as file:
            annotation = json.load(file)["annotation"]["point"]
        if isinstance(annotation, dict):
            point = [annotation[axis] for axis in ("x", "y", "z")]
        elif isinstance(annotation, (list, tuple)) and len(annotation) == 3:
            point = annotation
        else:
            raise ValueError(
                f"Expected a 3D annotation.point in {point_path}, got {annotation!r}."
            )
        point = np.asarray(point, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"Invalid finite XYZ point in {point_path}: {point!r}.")
        points.append((timestamp_ns, tuple(float(value) for value in point)))
    return points


def build_acoustic_rows(
    data_root,
    val_sequences,
    test_sequences,
    max_sync_delta_ms=100.0,
    window_seconds=1.0,
    max_audio_gap_ms=100.0,
    train_split="train",
    val_split="val",
    test_split="test",
):
    root = _resolve_data_root(data_root).resolve()
    if (root / "v1").is_dir():
        root = root / "v1"
    if not root.is_dir():
        raise NotADirectoryError(f"MMAUD data directory does not exist: {root}")
    if not math.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
        raise ValueError("--max-sync-delta-ms must be finite and non-negative.")
    if not math.isfinite(max_audio_gap_ms) or max_audio_gap_ms <= 0:
        raise ValueError("--max-audio-gap-ms must be finite and positive.")
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("--window-seconds must be finite and positive.")
    if len({train_split, val_split, test_split}) != 3:
        raise ValueError("Train, validation, and test split labels must be distinct.")

    sequence_dirs = {
        child.name: child
        for child in root.iterdir()
        if child.is_dir()
        and all((child / f"{mic_name}_audio" / "timestamps.csv").is_file()
                for mic_name in MIC_NAMES)
    }
    if not sequence_dirs:
        raise FileNotFoundError(
            f"No recordings with four audio timestamp indexes found under {root}."
        )

    sequence_keys = {_sequence_key(name) for name in sequence_dirs}
    val_keys = _parse_sequence_names(val_sequences, "--val")
    test_keys = _parse_sequence_names(test_sequences, "--test")
    if val_keys & test_keys:
        raise ValueError("--val and --test recordings must not overlap.")
    unknown = (val_keys | test_keys) - sequence_keys
    if unknown:
        raise ValueError(
            "Unknown --val/--test recording(s): "
            + ", ".join(sorted(unknown))
            + ". Available: "
            + ", ".join(sorted(sequence_dirs))
        )
    train_keys = sequence_keys - val_keys - test_keys
    if not train_keys:
        raise ValueError("At least one recording must remain for training.")

    split_by_key = {
        **{key: train_split for key in train_keys},
        **{key: val_split for key in val_keys},
        **{key: test_split for key in test_keys},
    }
    sync_delta_ns = int(max_sync_delta_ms * 1_000_000)
    gap_limit_ns = int(max_audio_gap_ms * 1_000_000)
    window_frames = math.ceil(
        window_seconds * MP3_SAMPLE_RATE / MP3_SAMPLES_PER_FRAME
    )
    rows = []
    packet_tables = {}
    counts = {split: 0 for split in (train_split, val_split, test_split)}

    for sequence, sequence_dir in sequence_dirs.items():
        sequence_key = _sequence_key(sequence)
        split = split_by_key[sequence_key]
        packet_tables[sequence] = [
            _read_audio_packets(sequence_dir, mic_name) for mic_name in MIC_NAMES
        ]
        packet_times = [
            np.asarray([packet.timestamp_ns for packet in packets], dtype=np.int64)
            for packets in packet_tables[sequence]
        ]
        ground_truth = _read_leica_relative_points(sequence_dir)
        for timestamp_ns, target in ground_truth:
            packet_end_indices = []
            valid_window = True
            for timestamps in packet_times:
                packet_end = int(np.searchsorted(timestamps, timestamp_ns, side="right")) - 1
                if packet_end < 0 or timestamp_ns - int(timestamps[packet_end]) > sync_delta_ns:
                    valid_window = False
                    break
                packet_start = packet_end - window_frames + 1
                if packet_start < 0:
                    valid_window = False
                    break
                packet_window_times = timestamps[packet_start:packet_end + 1]
                if len(packet_window_times) > 1 and np.any(
                    np.diff(packet_window_times) > gap_limit_ns
                ):
                    valid_window = False
                    break
                packet_end_indices.append(packet_end)
            if not valid_window:
                continue
            rows.append(AcousticSampleIndex(
                sequence=sequence,
                split=split,
                timestamp_ns=timestamp_ns,
                packet_end_indices=tuple(packet_end_indices),
                target=target,
            ))
            counts[split] += 1

    empty_splits = [split for split, count in counts.items() if count == 0]
    if empty_splits:
        raise ValueError(
            "No four-mic audio windows matched relative Leica annotations for "
            f"split(s): {', '.join(empty_splits)}."
        )
    print(
        f"Loaded {len(rows)} synchronized four-mic audio windows from {root}: "
        + ", ".join(f"{split}={counts[split]}" for split in counts)
    )
    return rows, counts, packet_tables


def _packet_signature(packets):
    digest = hashlib.sha256()
    index_paths = sorted({packet.index_path for packet in packets})
    for index_path in index_paths:
        stat = index_path.stat()
        digest.update(str(index_path).encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    for packet in packets:
        digest.update(str(packet.timestamp_ns).encode("ascii"))
        digest.update(str(packet.path).encode("utf-8"))
    return digest.hexdigest()


def _load_packet_bytes(packet):
    array = np.load(packet.path, allow_pickle=False)
    if array.dtype != np.uint8 or array.ndim != 1:
        raise ValueError(
            f"Expected a 1D uint8 MP3 payload in {packet.path}, "
            f"got shape={array.shape}, dtype={array.dtype}."
        )
    payload = array.tobytes()
    header = parse_mp3_frame_header(payload)
    if header["sample_rate"] != MP3_SAMPLE_RATE:
        raise ValueError(
            f"Expected {MP3_SAMPLE_RATE} Hz MP3 frames in {packet.path}, "
            f"got {header['sample_rate']} Hz."
        )
    if header["frame_length"] != len(payload):
        raise ValueError(
            f"Expected one complete MP3 frame ({header['frame_length']} bytes) "
            f"in {packet.path}, got {len(payload)} bytes."
        )
    return payload


def _ensure_pcm_cache(packets, cache_path, target_sample_rate):
    metadata_path = cache_path.with_suffix(".json")
    signature = _packet_signature(packets)
    if cache_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("source_signature") == signature
            and metadata.get("target_sample_rate") == target_sample_rate
        ):
            return metadata

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_load_packet_bytes(packet) for packet in packets)
    decoded = miniaudio.decode(
        payload,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
        sample_rate=target_sample_rate,
    )
    waveform = np.asarray(decoded.samples, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError(f"MP3 decoder returned no mono samples for {packets[0].path}.")

    expected_samples = round(
        len(packets) * MP3_SAMPLES_PER_FRAME * target_sample_rate / MP3_SAMPLE_RATE
    )
    metadata = {
        "source_signature": signature,
        "packet_count": len(packets),
        "encoded_sample_rate": MP3_SAMPLE_RATE,
        "target_sample_rate": target_sample_rate,
        "samples_per_packet": MP3_SAMPLES_PER_FRAME,
        "decoded_sample_count": int(waveform.size),
        "decoder_delay_samples": max(0, expected_samples - int(waveform.size)),
    }
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", suffix=".npy", dir=cache_path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            np.save(file, waveform)
        os.replace(temporary_path, cache_path)
        metadata_temporary = metadata_path.with_suffix(".json.tmp")
        metadata_temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.replace(metadata_temporary, metadata_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return metadata


class AcousticWindowDataset(Dataset):
    def __init__(
        self,
        rows,
        packet_tables,
        split,
        cache_dir,
        sample_rate=41_800,
        window_seconds=1.0,
        align_by_timestamps=False,
    ):
        self.samples = [row for row in rows if row.split == split]
        if not self.samples:
            raise ValueError(f"No samples found for split {split!r}.")
        if sample_rate < 1:
            raise ValueError("sample_rate must be positive.")
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive.")
        self.sample_rate = sample_rate
        self.window_samples = round(sample_rate * window_seconds)
        self.align_by_timestamps = align_by_timestamps
        self.cache_dir = Path(cache_dir)
        self.packet_tables = packet_tables
        self.cache_metadata = {}
        self._wave_cache = {}
        sequences = sorted({row.sequence for row in self.samples})
        for sequence in sequences:
            self.cache_metadata[sequence] = []
            for mic_index, packets in enumerate(packet_tables[sequence]):
                cache_path = self.cache_dir / (
                    f"{_sequence_key(sequence)}_{MIC_NAMES[mic_index]}_{sample_rate}.npy"
                )
                metadata = _ensure_pcm_cache(packets, cache_path, sample_rate)
                self.cache_metadata[sequence].append((cache_path, metadata))

    def __len__(self):
        return len(self.samples)

    def _waveform(self, sequence, mic_index):
        key = (sequence, mic_index)
        if key not in self._wave_cache:
            cache_path, metadata = self.cache_metadata[sequence][mic_index]
            waveform = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            self._wave_cache[key] = (waveform, metadata)
        return self._wave_cache[key]

    def __getitem__(self, index):
        sample = self.samples[index]
        channels = []
        samples_per_packet = (
            MP3_SAMPLES_PER_FRAME * self.sample_rate / MP3_SAMPLE_RATE
        )
        for mic_index, packet_end in enumerate(sample.packet_end_indices):
            waveform, metadata = self._waveform(sample.sequence, mic_index)
            decoder_delay = metadata["decoder_delay_samples"]
            if self.align_by_timestamps:
                packet_timestamp_ns = self.packet_tables[
                    sample.sequence
                ][mic_index][packet_end].timestamp_ns
                end_sample = round(
                    packet_end * samples_per_packet
                    + (sample.timestamp_ns - packet_timestamp_ns)
                    * self.sample_rate
                    / 1_000_000_000
                ) - decoder_delay
            else:
                end_sample = (
                    round((packet_end + 1) * samples_per_packet)
                    - decoder_delay
                )
            start_sample = end_sample - self.window_samples
            window = np.zeros(self.window_samples, dtype=np.float32)
            source_start = max(start_sample, 0)
            source_end = min(end_sample, len(waveform))
            if source_end > source_start:
                destination_start = source_start - start_sample
                destination_end = destination_start + source_end - source_start
                window[destination_start:destination_end] = waveform[source_start:source_end]
            channels.append(window)
        waveform = np.stack(channels, axis=0)
        target = torch.tensor(sample.target, dtype=torch.float32)
        return torch.from_numpy(waveform), target
