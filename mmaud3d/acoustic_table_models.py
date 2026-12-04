"""Table-baseline acoustic encoders for 3D prism localization.

Pairs from the method table (existing project methods are not duplicated here):

* waveform → SoundNet, wav2vec 2.0
* STFT → SELDNet, ResNet
* Mel → PANNs (CNN14), AST
* MFCC → SVR, Random Forest
* multichannel time difference (GCC-PHAT) → MLP

Mel+LSTM and hyperbolic multilateration already exist as ``--model lstm`` /
``--repr mel`` and ``--model gcc-phat``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mmaud3d.acoustic_data import MIC_COUNT
from mmaud3d.acoustic_models import AudioRepresentation, _make_dct, _make_mel_filterbank


TABLE_MODEL_NAMES = (
    "soundnet",
    "wav2vec2",
    "seldnet",
    "resnet",
    "panns",
    "ast",
    "svr",
    "rf",
    "mlp",
)

SKLEARN_MODEL_NAMES = ("svr", "rf")

MODEL_DEFAULT_REPR = {
    "soundnet": "wave",
    "wav2vec2": "wave",
    "seldnet": "stft",
    "resnet": "stft",
    "panns": "mel",
    "ast": "mel",
    "svr": "mfcc",
    "rf": "mfcc",
    "mlp": "gcc-phat",
}

WAV2VEC2_TARGET_RATE = 16_000


def _regression_head(in_features, hidden_size):
    return nn.Sequential(
        nn.Linear(in_features, hidden_size),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_size, 3),
    )


def _resample_linear(audio, source_rate, target_rate):
    if source_rate == target_rate:
        return audio
    length = audio.shape[-1]
    new_length = max(1, int(round(length * target_rate / source_rate)))
    return F.interpolate(
        audio, size=new_length, mode="linear", align_corners=False
    )


class ChannelSpectralExtractor(nn.Module):
    """Per-mic STFT / Mel / MFCC with shape (batch, 4, bins, time)."""

    def __init__(
        self,
        representation,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
    ):
        super().__init__()
        if representation not in ("stft", "mel", "mfcc"):
            raise ValueError(
                f"ChannelSpectralExtractor supports stft/mel/mfcc, got {representation!r}."
            )
        self.representation = representation
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length or max(1, round(sample_rate * 0.01))
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer(
            "mel_filterbank", _make_mel_filterbank(sample_rate, n_fft, n_mels)
        )
        self.register_buffer("dct", _make_dct(n_mfcc, n_mels))

    @property
    def n_bins(self):
        if self.representation == "stft":
            return self.n_fft // 2 + 1
        if self.representation == "mel":
            return self.n_mels
        return self.n_mfcc

    def forward(self, audio):
        if audio.ndim != 3 or audio.shape[1] != MIC_COUNT:
            raise ValueError(
                "Audio input must have shape (batch, 4 microphones, samples)."
            )
        batch, channels, length = audio.shape
        if length < self.n_fft:
            audio = F.pad(audio, (0, self.n_fft - length))
            length = audio.shape[-1]
        flat = audio.reshape(batch * channels, length)
        spectrum = torch.stft(
            flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        ).abs()
        spectrum = spectrum.reshape(batch, channels, self.n_fft // 2 + 1, -1)
        if self.representation == "stft":
            return torch.log1p(spectrum)
        mel = torch.einsum("mf,bcft->bcmt", self.mel_filterbank, spectrum)
        if self.representation == "mel":
            return torch.log1p(mel)
        log_mel = torch.log(mel.clamp_min(1e-6))
        return torch.einsum("km,bcmt->bckt", self.dct, log_mel)


class SoundNetEncoder(nn.Module):
    """SoundNet-style 1D CNN on raw multichannel waveforms (Aytar et al.)."""

    def __init__(self, in_channels=MIC_COUNT, out_dim=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=64, stride=2, padding=32),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8),
            nn.Conv1d(16, 32, kernel_size=32, stride=2, padding=16),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8),
            nn.Conv1d(32, 64, kernel_size=16, stride=2, padding=8),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=8, stride=2, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, out_dim, kernel_size=4, stride=2, padding=2),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.out_dim = out_dim

    def forward(self, audio):
        return self.layers(audio).squeeze(-1)


class SoundNetAcousticRegressor(nn.Module):
    def __init__(self, hidden_size=128, **_unused):
        super().__init__()
        self.model_name = "soundnet"
        self.encoder = SoundNetEncoder(out_dim=max(hidden_size, 128))
        self.head = _regression_head(self.encoder.out_dim, hidden_size)

    def forward(self, audio):
        if audio.ndim != 3 or audio.shape[1] != MIC_COUNT:
            raise ValueError(
                "Audio input must have shape (batch, 4 microphones, samples)."
            )
        return self.head(self.encoder(audio))


class Wav2Vec2AcousticRegressor(nn.Module):
    """wav2vec 2.0 encoder with a 3D regression head (Baevski et al., NeurIPS 2020)."""

    def __init__(
        self,
        sample_rate=41_800,
        hidden_size=128,
        pretrained=False,
        pretrained_name="facebook/wav2vec2-base",
        compact=False,
        **_unused,
    ):
        super().__init__()
        self.model_name = "wav2vec2"
        self.sample_rate = sample_rate
        try:
            from transformers import Wav2Vec2Config, Wav2Vec2Model
        except ImportError as exc:
            raise ImportError(
                "wav2vec2 requires transformers. Install requirements.txt first."
            ) from exc
        if pretrained:
            self.backbone = Wav2Vec2Model.from_pretrained(pretrained_name)
        elif compact:
            self.backbone = Wav2Vec2Model(
                Wav2Vec2Config(
                    hidden_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    intermediate_size=128,
                    conv_dim=(32, 32, 32),
                    conv_stride=(2, 2, 2),
                    conv_kernel=(5, 5, 5),
                    num_conv_pos_embeddings=16,
                )
            )
        else:
            # Local config avoids a Hub download during offline / unit tests.
            self.backbone = Wav2Vec2Model(Wav2Vec2Config())
        self.head = _regression_head(self.backbone.config.hidden_size, hidden_size)

    def forward(self, audio):
        if audio.ndim != 3 or audio.shape[1] != MIC_COUNT:
            raise ValueError(
                "Audio input must have shape (batch, 4 microphones, samples)."
            )
        mono = audio.mean(dim=1, keepdim=True)
        mono = _resample_linear(mono, self.sample_rate, WAV2VEC2_TARGET_RATE).squeeze(1)
        hidden = self.backbone(mono).last_hidden_state
        return self.head(hidden.mean(dim=1))


class SELDNetEncoder(nn.Module):
    """SELDNet-style CRNN on multichannel spectrograms (Adavanne et al.)."""

    def __init__(self, in_channels, hidden_size=128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.out_dim = hidden_size * 2

    def forward(self, spectrogram):
        features = self.cnn(spectrogram)
        batch, channels, freq, time = features.shape
        sequence = features.mean(dim=2).transpose(1, 2)
        sequence, _ = self.gru(sequence)
        return sequence.mean(dim=1)


class SELDNetAcousticRegressor(nn.Module):
    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        hidden_size=128,
        **_unused,
    ):
        super().__init__()
        self.model_name = "seldnet"
        self.features = ChannelSpectralExtractor(
            "stft",
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        self.encoder = SELDNetEncoder(MIC_COUNT, hidden_size=hidden_size)
        self.head = _regression_head(self.encoder.out_dim, hidden_size)

    def forward(self, audio):
        return self.head(self.encoder(self.features(audio)))


class ResidualSpectrogramBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class SpectrogramResNetEncoder(nn.Module):
    """Compact ResNet backbone for multichannel STFT maps."""

    def __init__(self, in_channels, out_dim=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(ResidualSpectrogramBlock(64), ResidualSpectrogramBlock(64))
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(
            ResidualSpectrogramBlock(128), ResidualSpectrogramBlock(128)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = out_dim
        self.proj = nn.Linear(128, out_dim)

    def forward(self, spectrogram):
        x = self.stem(spectrogram)
        x = self.layer1(x)
        x = self.down2(x)
        x = self.layer2(x)
        x = self.pool(x).flatten(1)
        return self.proj(x)


class ResNetAcousticRegressor(nn.Module):
    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        hidden_size=128,
        **_unused,
    ):
        super().__init__()
        self.model_name = "resnet"
        self.features = ChannelSpectralExtractor(
            "stft",
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        self.encoder = SpectrogramResNetEncoder(MIC_COUNT, out_dim=max(hidden_size, 128))
        self.head = _regression_head(self.encoder.out_dim, hidden_size)

    def forward(self, audio):
        return self.head(self.encoder(self.features(audio)))


class _SafeAvgPool2d(nn.Module):
    def forward(self, x):
        if x.shape[-1] < 2 or x.shape[-2] < 2:
            return x
        return F.avg_pool2d(x, kernel_size=2)


class CNN14Encoder(nn.Module):
    """PANNs CNN14-style mel encoder (Kong et al., 2020), localization head only."""

    def __init__(self, in_channels=1, out_dim=512):
        super().__init__()
        channels = [in_channels, 64, 128, 256, 512, 1024, out_dim]

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                _SafeAvgPool2d(),
            )

        self.blocks = nn.ModuleList(
            [block(channels[i], channels[i + 1]) for i in range(len(channels) - 1)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = out_dim

    def forward(self, mel):
        x = mel
        for block in self.blocks:
            x = block(x)
        return self.pool(x).flatten(1)


class PANNsAcousticRegressor(nn.Module):
    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        hidden_size=128,
        **_unused,
    ):
        super().__init__()
        self.model_name = "panns"
        self.features = ChannelSpectralExtractor(
            "mel",
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.encoder = CNN14Encoder(in_channels=1, out_dim=512)
        self.head = _regression_head(self.encoder.out_dim, hidden_size)

    def forward(self, audio):
        mel = self.features(audio).mean(dim=1, keepdim=True)
        return self.head(self.encoder(mel))


class ASTAcousticRegressor(nn.Module):
    """Audio Spectrogram Transformer-style encoder (Gong et al., 2021)."""

    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        hidden_size=128,
        embed_dim=192,
        num_heads=4,
        num_layers=4,
        patch_size=16,
        pretrained=False,
        pretrained_name="MIT/ast-finetuned-audioset-10-10-0.4593",
        **_unused,
    ):
        super().__init__()
        self.model_name = "ast"
        self.features = ChannelSpectralExtractor(
            "mel",
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.use_hf = False
        self.hf_backbone = None
        if pretrained:
            try:
                from transformers import ASTModel

                self.hf_backbone = ASTModel.from_pretrained(pretrained_name)
                self.use_hf = True
                self.head = _regression_head(
                    self.hf_backbone.config.hidden_size, hidden_size
                )
                return
            except Exception:
                self.use_hf = False
                self.hf_backbone = None

        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.patch_embed = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = _regression_head(embed_dim, hidden_size)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _pad_to_patches(self, mel):
        _batch, _channels, height, width = mel.shape
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            mel = F.pad(mel, (0, pad_w, 0, pad_h))
        return mel

    def forward(self, audio):
        mel = self.features(audio).mean(dim=1, keepdim=True)
        if self.use_hf:
            # HF AST expects (batch, time, freq); interpolate to a stable grid.
            target = F.interpolate(mel, size=(128, 1024), mode="bilinear", align_corners=False)
            inputs = target.squeeze(1).transpose(1, 2)
            hidden = self.hf_backbone(input_values=inputs).last_hidden_state
            return self.head(hidden[:, 0])
        mel = self._pad_to_patches(mel)
        tokens = self.patch_embed(mel).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        tokens = self.norm(self.transformer(tokens))
        return self.head(tokens[:, 0])


class MLPAudioEncoder(nn.Module):
    """Temporal-mean MLP over GCC-PHAT / sequence features."""

    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
        )
        self.out_dim = hidden_size

    def forward(self, sequence):
        return self.net(sequence.mean(dim=1))


class MLPAcousticRegressor(nn.Module):
    def __init__(
        self,
        representation="gcc-phat",
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
        wave_patch_ms=10.0,
        spatial_max_lag_ms=1.0,
        hidden_size=128,
        **_unused,
    ):
        super().__init__()
        self.model_name = "mlp"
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
        self.encoder = MLPAudioEncoder(self.representation.output_size, hidden_size)
        self.head = _regression_head(self.encoder.out_dim, hidden_size)

    def forward(self, audio):
        return self.head(self.encoder(self.representation(audio)))


class _SklearnMFCCRegressor:
    """Shared MFCC pooling + sklearn fit/predict interface for SVR and RF."""

    model_name = "sklearn"
    estimator_key = "estimator"

    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
        **_unused,
    ):
        self.feature_extractor = ChannelSpectralExtractor(
            "mfcc",
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            n_mfcc=n_mfcc,
        )
        self.model = None
        self.is_fitted = False
        self._device = torch.device("cpu")

    def parameters(self):
        return []

    def to(self, device):
        self._device = torch.device(device) if not isinstance(device, torch.device) else device
        self.feature_extractor.to(self._device)
        return self

    def train(self, mode=True):
        return self

    def eval(self):
        return self

    def state_dict(self):
        return {
            self.estimator_key: self.model,
            "is_fitted": self.is_fitted,
            "feature_extractor": self.feature_extractor.state_dict(),
        }

    def load_state_dict(self, state):
        self.model = state.get(self.estimator_key, state.get("svr", state.get("rf")))
        self.is_fitted = bool(state.get("is_fitted", True))
        self.feature_extractor.load_state_dict(state["feature_extractor"])

    @torch.no_grad()
    def extract_features(self, audio):
        if isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio)
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        features = self.feature_extractor(audio.to(self._device))
        pooled = torch.cat(
            (features.mean(dim=-1), features.std(dim=-1).clamp_min(1e-6)), dim=-1
        )
        return pooled.flatten(1).cpu().numpy()

    def fit(self, feature_matrix, targets):
        self.model.fit(feature_matrix, targets)
        self.is_fitted = True
        return self

    def predict_numpy(self, feature_matrix):
        if not self.is_fitted:
            raise RuntimeError(
                f"{self.model_name.upper()} model must be fit before predict."
            )
        return np.asarray(self.model.predict(feature_matrix), dtype=np.float32)

    def __call__(self, audio):
        return self.forward(audio)

    def forward(self, audio):
        features = self.extract_features(audio)
        prediction = self.predict_numpy(features)
        return torch.from_numpy(prediction)


class SVRAcousticRegressor(_SklearnMFCCRegressor):
    """Sklearn multi-output SVR over pooled MFCC features."""

    model_name = "svr"
    estimator_key = "svr"

    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
        C=10.0,
        epsilon=0.1,
        **_unused,
    ):
        try:
            from sklearn.multioutput import MultiOutputRegressor
            from sklearn.svm import SVR
        except ImportError as exc:
            raise ImportError(
                "SVR requires scikit-learn. Install requirements.txt first."
            ) from exc
        super().__init__(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            n_mfcc=n_mfcc,
        )
        self.model = MultiOutputRegressor(
            SVR(kernel="rbf", C=C, epsilon=epsilon, gamma="scale")
        )


class RFAcousticRegressor(_SklearnMFCCRegressor):
    """Sklearn Random Forest regressor over pooled MFCC features."""

    model_name = "rf"
    estimator_key = "rf"

    def __init__(
        self,
        sample_rate=41_800,
        n_fft=1_024,
        hop_length=None,
        n_mels=64,
        n_mfcc=40,
        n_estimators=200,
        max_depth=None,
        random_state=42,
        **_unused,
    ):
        try:
            from sklearn.ensemble import RandomForestRegressor
        except ImportError as exc:
            raise ImportError(
                "Random Forest requires scikit-learn. Install requirements.txt first."
            ) from exc
        super().__init__(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            n_mfcc=n_mfcc,
        )
        self.model = RandomForestRegressor(
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            random_state=int(random_state),
            n_jobs=-1,
        )


def create_table_model(model_name, **kwargs):
    pretrained = bool(kwargs.pop("pretrained", False))
    kwargs["pretrained"] = pretrained
    if model_name == "soundnet":
        return SoundNetAcousticRegressor(**kwargs)
    if model_name == "wav2vec2":
        return Wav2Vec2AcousticRegressor(**kwargs)
    if model_name == "seldnet":
        return SELDNetAcousticRegressor(**kwargs)
    if model_name == "resnet":
        return ResNetAcousticRegressor(**kwargs)
    if model_name == "panns":
        return PANNsAcousticRegressor(**kwargs)
    if model_name == "ast":
        return ASTAcousticRegressor(**kwargs)
    if model_name == "mlp":
        return MLPAcousticRegressor(**kwargs)
    if model_name == "svr":
        kwargs.pop("pretrained", None)
        return SVRAcousticRegressor(**kwargs)
    if model_name == "rf":
        kwargs.pop("pretrained", None)
        return RFAcousticRegressor(**kwargs)
    raise ValueError(f"Unsupported table acoustic model: {model_name!r}.")
