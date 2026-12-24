"""HearForMe — Model tanımları."""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class BaselineCNN(nn.Module):
    """Log-mel spektrogram üzerinde sıfırdan eğitilen 4 bloklu CNN. Girdi: (B, 1, n_mels, n_frames)."""

    def __init__(self, n_classes=50, channels=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(ConvBlock(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
