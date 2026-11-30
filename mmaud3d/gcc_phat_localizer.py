import itertools
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


_MIC_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_MAX_ACCEPTED_RMS_RESIDUAL_M = 0.2
_MIC_RADIUS_M = 0.467463
_MIC_HEIGHT_M = -0.528565
_BASE_MIC_POSITIONS = np.asarray([
    (0.0, _MIC_RADIUS_M, _MIC_HEIGHT_M),
    (_MIC_RADIUS_M, 0.0, _MIC_HEIGHT_M),
    (0.0, -_MIC_RADIUS_M, _MIC_HEIGHT_M),
    (-_MIC_RADIUS_M, 0.0, _MIC_HEIGHT_M),
], dtype=np.float64)


class TdoaResidualError(ValueError):
    pass


def _interpolated_peak(correlation, peak_index):
    if peak_index <= 0 or peak_index >= len(correlation) - 1:
        return float(peak_index)
    left, center, right = correlation[peak_index - 1:peak_index + 2]
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-12:
        return float(peak_index)
    return float(peak_index) + 0.5 * (left - right) / denominator


def gcc_phat_delays(
    audio,
    sample_rate,
    sound_speed=343.0,
    frame_seconds=0.1,
):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 2 or audio.shape[0] != 4:
        raise ValueError("GCC-PHAT audio must have shape (4 microphones, samples).")
    if sample_rate < 1 or not math.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError("sample_rate and sound_speed must be positive.")
    if not math.isfinite(frame_seconds) or frame_seconds <= 0:
        raise ValueError("frame_seconds must be finite and positive.")
    if audio.shape[1] < round(sample_rate * 0.05):
        raise ValueError("GCC-PHAT needs at least 50 ms of audio.")

    max_baseline = max(
        np.linalg.norm(_BASE_MIC_POSITIONS[i] - _BASE_MIC_POSITIONS[j])
        for i, j in _MIC_PAIRS
    )
    max_lag = math.ceil(max_baseline / sound_speed * sample_rate) + math.ceil(
        sample_rate * 0.002
    )
    frame_length = min(audio.shape[1], max(512, round(sample_rate * frame_seconds)))
    frame_hop = max(1, frame_length // 2)
    fft_length = 1 << (2 * frame_length - 1).bit_length()
    window = np.hanning(frame_length)
    pair_delays = [[] for _ in _MIC_PAIRS]

    starts = list(range(0, audio.shape[1] - frame_length + 1, frame_hop))
    if not starts:
        starts = [0]
    for start in starts:
        frame = audio[:, start:start + frame_length]
        frame = frame - frame.mean(axis=1, keepdims=True)
        if np.max(np.mean(frame ** 2, axis=1)) < 1e-10:
            continue
        spectra = np.fft.rfft(frame * window, n=fft_length, axis=1)
        for pair_index, (first, second) in enumerate(_MIC_PAIRS):
            cross_power = spectra[first] * spectra[second].conj()
            cross_power /= np.maximum(np.abs(cross_power), 1e-12)
            correlation = np.fft.irfft(cross_power, n=fft_length)
            lags = np.concatenate((correlation[-max_lag:], correlation[:max_lag + 1]))
            peak_index = int(np.argmax(lags))
            if peak_index <= 1 or peak_index >= len(lags) - 2:
                continue
            fractional_index = _interpolated_peak(lags, peak_index)
            pair_delays[pair_index].append(
                (fractional_index - max_lag) / sample_rate
            )

    return np.asarray([
        float(np.median(delays)) if delays else np.nan
        for delays in pair_delays
    ], dtype=np.float64)


def _predicted_delays(targets, mic_positions, rotation, translation, sound_speed):
    microphones = mic_positions @ rotation.T + translation
    distances = np.linalg.norm(targets[:, None, :] - microphones[None, :, :], axis=2)
    return np.column_stack([
        (distances[:, first] - distances[:, second]) / sound_speed
        for first, second in _MIC_PAIRS
    ])


def calibrate_array_to_leica(tdoa_seconds, targets, sound_speed=343.0):
    if not math.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError("sound_speed must be finite and positive.")
    tdoa_seconds = np.asarray(tdoa_seconds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if tdoa_seconds.ndim != 2 or tdoa_seconds.shape[1] != len(_MIC_PAIRS):
        raise ValueError("tdoa_seconds must have shape (samples, 6).")
    if targets.shape != (len(tdoa_seconds), 3):
        raise ValueError("targets must have shape (samples, 3).")
    valid = np.isfinite(tdoa_seconds).all(axis=1) & np.isfinite(targets).all(axis=1)
    tdoa_seconds = tdoa_seconds[valid]
    targets = targets[valid]
    if len(targets) < 6:
        raise ValueError(
            "At least six synchronized calibration samples with valid GCC-PHAT "
            "delays are required."
        )

    best = None
    for permutation in itertools.permutations(range(4)):
        mic_positions = _BASE_MIC_POSITIONS[list(permutation)]

        def residual(parameters):
            rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
            translation = parameters[3:6]
            biases = np.concatenate(([0.0], parameters[6:9] * 0.001))
            biases -= biases.mean()
            predicted = _predicted_delays(
                targets, mic_positions, rotation, translation, sound_speed
            )
            clock_offsets = np.column_stack([
                biases[first] - biases[second]
                for first, second in _MIC_PAIRS
            ])
            return (predicted + clock_offsets - tdoa_seconds).ravel()

        initial = np.zeros(9, dtype=np.float64)
        fit = least_squares(
            residual,
            initial,
            bounds=(
                np.asarray([-math.pi] * 3 + [-50.0] * 3 + [-5.0] * 3),
                np.asarray([math.pi] * 3 + [50.0] * 3 + [5.0] * 3),
            ),
            loss="soft_l1",
            f_scale=5e-5,
            max_nfev=500,
        )
        residuals = residual(fit.x).reshape(-1, len(_MIC_PAIRS))
        rms_delay = float(np.sqrt(np.mean(residuals ** 2)))
        is_better = best is None or (
            fit.success and not best["optimizer_success"]
        ) or (
            fit.success == best["optimizer_success"]
            and rms_delay < best["rms_delay_seconds"]
        )
        if is_better:
            biases = np.concatenate(([0.0], fit.x[6:9] * 0.001))
            biases -= biases.mean()
            best = {
                "rotation_array_to_leica": Rotation.from_rotvec(
                    fit.x[:3]
                ).as_matrix(),
                "translation_array_to_leica_m": fit.x[3:6].copy(),
                "channel_time_offsets_seconds": biases,
                "channel_to_cad_mic_order": permutation,
                "rms_delay_seconds": rms_delay,
                "calibration_sample_count": int(len(targets)),
                "optimizer_success": bool(fit.success),
                "optimizer_message": str(fit.message),
                "optimizer_evaluations": int(fit.nfev),
            }
    if best is None:
        raise RuntimeError("No microphone geometry calibration was attempted.")
    local_targets = (
        targets - best["translation_array_to_leica_m"]
    ) @ best["rotation_array_to_leica"]
    mic_plane_height = float(_BASE_MIC_POSITIONS[:, 2].mean())
    best["source_side"] = (
        1 if float(np.median(local_targets[:, 2])) >= mic_plane_height else -1
    )
    return best


def localize_tdoa(
    tdoa_seconds,
    channel_time_offsets_seconds,
    channel_to_cad_mic_order,
    sound_speed=343.0,
    initial_position=None,
    source_side=1,
    return_info=False,
):
    if not math.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError("sound_speed must be finite and positive.")
    tdoa_seconds = np.asarray(tdoa_seconds, dtype=np.float64)
    if tdoa_seconds.shape != (len(_MIC_PAIRS),) or not np.isfinite(tdoa_seconds).all():
        raise ValueError("A finite six-pair GCC-PHAT delay vector is required.")
    biases = np.asarray(channel_time_offsets_seconds, dtype=np.float64)
    if biases.shape != (4,):
        raise ValueError("Four calibrated microphone time offsets are required.")
    if source_side not in (-1, 1):
        raise ValueError("source_side must be either -1 or 1.")
    mic_positions = _BASE_MIC_POSITIONS[list(channel_to_cad_mic_order)]
    corrected_delays = tdoa_seconds - np.asarray([
        biases[first] - biases[second] for first, second in _MIC_PAIRS
    ])
    baselines = np.asarray([
        mic_positions[first] - mic_positions[second]
        for first, second in _MIC_PAIRS
    ])
    direction = np.linalg.lstsq(
        -baselines, sound_speed * corrected_delays, rcond=None
    )[0]
    direction_norm = np.linalg.norm(direction)
    if direction_norm > 1.0:
        direction /= direction_norm
        vertical = 0.01 * source_side
    else:
        vertical = source_side * math.sqrt(max(1e-4, 1.0 - direction_norm ** 2))
    direction = np.asarray([direction[0], direction[1], vertical])
    direction /= np.linalg.norm(direction)
    mic_center = mic_positions.mean(axis=0)
    mic_plane_height = float(mic_positions[:, 2].mean())
    if source_side > 0:
        lower = np.asarray([-100.0, -100.0, mic_plane_height + 0.01])
        upper = np.asarray([100.0, 100.0, 100.0])
    else:
        lower = np.asarray([-100.0, -100.0, -100.0])
        upper = np.asarray([100.0, 100.0, mic_plane_height - 0.01])

    def tdoa_residual(position):
        distances = np.linalg.norm(position[None, :] - mic_positions, axis=1)
        return np.asarray([
            (distances[first] - distances[second]) -
            sound_speed * corrected_delays[pair_index]
            for pair_index, (first, second) in enumerate(_MIC_PAIRS)
        ])

    prior_position = None
    if initial_position is not None:
        prior_position = np.clip(
            np.asarray(initial_position, dtype=np.float64),
            lower + 1e-6,
            upper - 1e-6,
        )

    def residual(position):
        tdoa_values = tdoa_residual(position)
        if prior_position is None:
            return tdoa_values
        # Prefer nearby ranges when several positions explain the TDOAs similarly.
        return np.concatenate((tdoa_values, (position - prior_position) / 25.0))

    def solve(start):
        return least_squares(
            residual,
            np.clip(start, lower + 1e-6, upper - 1e-6),
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=0.1,
            max_nfev=100,
            x_scale=10.0,
        )
    if initial_position is None:
        starts = [
            mic_center + distance * direction for distance in (5.0, 15.0, 40.0)
        ]
    else:
        starts = [prior_position]
    best = min(
        (solve(start) for start in starts),
        key=lambda fit: float(np.dot(fit.fun, fit.fun)),
    )
    if (
        prior_position is not None
        and np.linalg.norm(tdoa_residual(best.x)) / math.sqrt(len(_MIC_PAIRS))
        > _MAX_ACCEPTED_RMS_RESIDUAL_M
    ):
        fallback_starts = [
            mic_center + distance * direction for distance in (5.0, 15.0, 40.0)
        ]
        best = min(
            [best] + [solve(start) for start in fallback_starts],
            key=lambda fit: float(np.dot(fit.fun, fit.fun)),
        )
    if not np.isfinite(best.x).all():
        raise ValueError("GCC-PHAT multilateration returned a non-finite position.")
    residual_rms_m = float(
        np.linalg.norm(tdoa_residual(best.x)) / math.sqrt(len(_MIC_PAIRS))
    )
    if residual_rms_m > _MAX_ACCEPTED_RMS_RESIDUAL_M:
        raise TdoaResidualError(
            "GCC-PHAT multilateration residual is too large: "
            f"{residual_rms_m:.3f} m RMS exceeds "
            f"{_MAX_ACCEPTED_RMS_RESIDUAL_M:.3f} m."
        )
    info = {
        "optimizer_success": bool(best.success),
        "optimizer_message": str(best.message),
        "optimizer_evaluations": int(best.nfev),
        "residual_rms_m": residual_rms_m,
    }
    if return_info:
        return best.x, info
    return best.x


