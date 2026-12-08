"""Model definitions for CQT-LCNN (baseline), AASIST-L (raw waveform), and Wav2Vec 2.0 + Linear."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MFM(nn.Module):
    """Max-Feature-Map activation splitting channels in half."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1] // 2
        return torch.maximum(x[:, :c], x[:, c:])


class CQTLCNN(nn.Module):
    """Spectral Baseline: log-magnitude STFT/CQT-like front-end + Light CNN."""

    def __init__(self, n_fft: int = 512, hop_length: int = 160):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            MFM(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 48, kernel_size=3, padding=1),
            MFM(),
            nn.BatchNorm2d(24),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 64, kernel_size=3, padding=1),
            MFM(),
            nn.BatchNorm2d(32),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )
        log_mag = torch.log1p(torch.abs(spec)).unsqueeze(1)
        h = self.features(log_mag)
        return self.classifier(h)


class AASISTL(nn.Module):
    """Compact raw-waveform spectro-temporal model (~85K params, AASIST-L family)."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=129, stride=16, padding=64, bias=False),
            nn.BatchNorm1d(32),
            nn.SELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.SELU(),
        )
        self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        self.head = nn.Linear(64, 2)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self.encoder(waveform.unsqueeze(1)).transpose(1, 2)
        attn_out, _ = self.attn(x, x, x)
        pooled = attn_out.mean(dim=1)
        return self.head(pooled)


class Wav2Vec2Classifier(nn.Module):
    """Self-supervised Wav2Vec 2.0 front-end with linear classification head."""

    def __init__(self, pretrained_name: str = "facebook/wav2vec2-base", freeze_fe: bool = True):
        super().__init__()
        from transformers import Wav2Vec2Model

        self.backbone = Wav2Vec2Model.from_pretrained(pretrained_name, use_kernels=False)
        if freeze_fe:
            self.backbone.feature_extractor._freeze_parameters()
        hidden_size = self.backbone.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        out = self.backbone(waveform).last_hidden_state
        pooled = out.mean(dim=1)
        return self.classifier(pooled)


def build_model(model_name: str, config: dict) -> nn.Module:
    if model_name == "cqt_lcnn":
        return CQTLCNN()
    if model_name == "aasist_l":
        return AASISTL()
    if model_name == "wav2vec2_linear":
        return Wav2Vec2Classifier(
            pretrained_name=config.get("wav2vec2_pretrained", "facebook/wav2vec2-base"),
            freeze_fe=config.get("freeze_wav2vec2_feature_extractor", True),
        )
    raise ValueError(f"Unknown model name: {model_name}")
