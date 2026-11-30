import math

import torch
from torch import nn
from torch.nn import functional as F

from mmaud3d.acoustic_data import MIC_COUNT


_MIC_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _hz_to_mel(frequency):
    return 2595.0 * math.log10(1.0 + frequency / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _make_mel_filterbank(sample_rate, n_fft, n_mels):
    mel_min = _hz_to_mel(0.0)
    mel_max = _hz_to_mel(sample_rate / 2.0)
    mel_points = torch.linspace(mel_min, mel_max, n_mels + 2)
    frequencies = torch.tensor(
        [_mel_to_hz(float(point)) for point in mel_points], dtype=torch.float32
    )
    bins = torch.floor((n_fft + 1) * frequencies / sample_rate).long()
    bins.clamp_(0, n_fft // 2)
    filterbank = torch.zeros(n_mels, n_fft // 2 + 1)
    for band in range(n_mels):
        left, center, right = (int(value) for value in bins[band:band + 3])
        if center > left:
            filterbank[band, left:center] = torch.linspace(
                0.0, 1.0, center - left
            )
        if right > center:
            filterbank[band, center:right] = torch.linspace(
                1.0, 0.0, right - center
            )
    return filterbank


def _make_dct(n_mfcc, n_mels):
    coefficients = torch.arange(n_mfcc, dtype=torch.float32).unsqueeze(1)
    bins = torch.arange(n_mels, dtype=torch.float32).unsqueeze(0)
    dct = torch.cos(math.pi / n_mels * (bins + 0.5) * coefficients)
    dct[0] *= math.sqrt(1.0 / n_mels)
    if n_mfcc > 1:
        dct[1:] *= math.sqrt(2.0 / n_mels)
    return dct


class AudioRepresentation(nn.Module):
    REPRESENTATIONS = ("wave", "stft", "mel", "mfcc", "gcc-phat")

    def __init__(
        self,
        representation,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
        wave_patch_ms=10.0,
        spatial_max_lag_ms=1.0,
    ):
        super().__init__()
        if representation not in self.REPRESENTATIONS:
            raise ValueError(f"Unsupported audio representation: {representation!r}.")
        if sample_rate < 1 or n_fft < 2:
            raise ValueError("sample_rate must be positive and n_fft must exceed one.")
        if n_mels < 1 or n_mfcc < 1 or n_mfcc > n_mels:
            raise ValueError("Require 1 <= n_mfcc <= n_mels.")
        if not math.isfinite(wave_patch_ms) or wave_patch_ms <= 0:
            raise ValueError("wave_patch_ms must be finite and positive.")
        if not math.isfinite(spatial_max_lag_ms) or spatial_max_lag_ms <= 0:
            raise ValueError("spatial_max_lag_ms must be finite and positive.")
        self.representation = representation
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length or max(1, round(sample_rate * 0.01))
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.wave_patch_length = max(1, round(sample_rate * wave_patch_ms / 1000.0))
        self.spatial_max_lag = max(
            1, round(sample_rate * spatial_max_lag_ms / 1000.0)
        )
        if self.spatial_max_lag >= n_fft:
            raise ValueError("spatial_max_lag_ms is too large for n_fft.")
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer(
            "mel_filterbank", _make_mel_filterbank(sample_rate, n_fft, n_mels)
        )
        self.register_buffer("dct", _make_dct(n_mfcc, n_mels))

    @property
    def output_size(self):
        if self.representation == "wave":
            return MIC_COUNT * self.wave_patch_length
        if self.representation == "stft":
            return MIC_COUNT * (self.n_fft // 2 + 1)
        if self.representation == "mel":
            return MIC_COUNT * self.n_mels
        if self.representation == "mfcc":
            return MIC_COUNT * self.n_mfcc
        return len(_MIC_PAIRS) * (2 * self.spatial_max_lag + 1)

    def _wave(self, audio):
        batch, channels, length = audio.shape
        pad = (-length) % self.wave_patch_length
        if pad:
            audio = F.pad(audio, (0, pad))
        frames = audio.reshape(
            batch, channels, -1, self.wave_patch_length
        ).permute(0, 2, 1, 3)
        return frames.reshape(batch, frames.shape[1], -1)

    def _spectrum(self, audio):
        batch, channels, length = audio.shape
        if length < self.n_fft:
            raise ValueError(
                f"Audio window length {length} is shorter than n_fft={self.n_fft}."
            )
        flat = audio.reshape(batch * channels, length)
        spectrum = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        ).abs()
        return spectrum.reshape(batch, channels, self.n_fft // 2 + 1, -1)

    def _spectral_features(self, audio):
        spectrum = self._spectrum(audio)
        if self.representation == "stft":
            features = torch.log1p(spectrum)
        else:
            mel = torch.einsum("mf,bcft->bcmt", self.mel_filterbank, spectrum)
            if self.representation == "mel":
                features = torch.log1p(mel)
            else:
                log_mel = torch.log(mel.clamp_min(1e-6))
                features = torch.einsum("km,bcmt->bckt", self.dct, log_mel)
        batch, channels, bins, frames = features.shape
        return features.permute(0, 3, 1, 2).reshape(batch, frames, channels * bins)

    def _spatial(self, audio):
        batch, channels, length = audio.shape
        frames = audio.unfold(-1, self.n_fft, self.hop_length)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        frames = frames * self.window
        n_corr = 2 * self.n_fft
        spectrum = torch.fft.rfft(frames, n=n_corr, dim=-1)
        spatial_features = []
        lag = self.spatial_max_lag
        for first, second in _MIC_PAIRS:
            cross_power = spectrum[:, first] * spectrum[:, second].conj()
            cross_power = cross_power / cross_power.abs().clamp_min(1e-8)
            correlation = torch.fft.irfft(cross_power, n=n_corr, dim=-1)
            selected = torch.cat(
                (correlation[..., -lag:], correlation[..., :lag + 1]), dim=-1
            )
            spatial_features.append(selected)
        stacked = torch.stack(spatial_features, dim=-2)
        return stacked.permute(0, 1, 2, 3).reshape(
            batch, frames.shape[2], -1
        )

    def forward(self, audio):
        if audio.ndim != 3 or audio.shape[1] != MIC_COUNT:
            raise ValueError(
                "Audio input must have shape (batch, 4 microphones, samples)."
            )
        if self.representation == "wave":
            return self._wave(audio)
        if self.representation == "gcc-phat":
            return self._spatial(audio)
        return self._spectral_features(audio)


class Conv1dAudioEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv1d(128, hidden_size, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_size),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, sequence):
        return self.layers(sequence.transpose(1, 2)).squeeze(-1)


class LSTMAudioEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.recurrent = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )

    def forward(self, sequence):
        sequence = self.input_projection(sequence)
        sequence, _ = self.recurrent(sequence)
        return sequence.mean(dim=1)


class MambaAudioEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError(
                "The Mamba encoder requires mamba-ssm. Install it in a supported "
                "Linux/CUDA environment, then rerun with --model mamba."
            ) from exc
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.sequence_model = Mamba(
            d_model=hidden_size, d_state=16, d_conv=4, expand=2
        )

    def forward(self, sequence):
        sequence = self.input_projection(sequence)
        sequence = self.sequence_model(sequence)
        return sequence.mean(dim=1)


class AcousticRegressor(nn.Module):
    def __init__(
        self,
        model_name,
        representation,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
        wave_patch_ms=10.0,
        spatial_max_lag_ms=1.0,
        hidden_size=128,
    ):
        super().__init__()
        self.model_name = model_name
        self.representation = AudioRepresentation(
            representation=representation,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            n_mfcc=n_mfcc,
            wave_patch_ms=wave_patch_ms,
            spatial_max_lag_ms=spatial_max_lag_ms,
        )
        feature_size = self.representation.output_size
        if model_name == "1dcnn":
            self.encoder = Conv1dAudioEncoder(feature_size, hidden_size)
            encoded_size = hidden_size
        elif model_name == "lstm":
            self.encoder = LSTMAudioEncoder(feature_size, hidden_size)
            encoded_size = hidden_size * 2
        elif model_name == "mamba":
            self.encoder = MambaAudioEncoder(feature_size, hidden_size)
            encoded_size = hidden_size
        else:
            raise ValueError(f"Unsupported acoustic model: {model_name!r}.")
        self.regression_head = nn.Sequential(
            nn.Linear(encoded_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 3),
        )

    def forward(self, audio):
        sequence = self.representation(audio)
        features = self.encoder(sequence)
        return self.regression_head(features)


def create_acoustic_model(model_name, **kwargs):
    return AcousticRegressor(model_name, **kwargs)
