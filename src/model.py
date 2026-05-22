"""ECG classification model architectures.

Two models optimized for different deployment targets:
- ECGNet: Full 1D CNN for server/edge GPU deployment
- ECGNetLite: Depthwise-separable 1D CNN for microcontrollers (<100KB)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv1d(nn.Module):
    """Depthwise separable 1D convolution block.

    Factorizes standard convolution into depthwise (per-channel)
    and pointwise (1x1) convolutions, reducing parameters by ~8-9x.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5,
                 stride: int = 1, padding: int = 2):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size, stride, padding, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.bn(x)


class ECGNet(nn.Module):
    """Full 1D CNN for ECG arrhythmia classification.

    5 convolutional blocks with increasing filter counts,
    designed for high accuracy on server or GPU edge devices.

    Architecture:
        Conv1d(32) → Conv1d(64) → Conv1d(128) → Conv1d(128) → Conv1d(64)
        → GlobalAvgPool → FC(64) → FC(32) → FC(num_classes)

    Args:
        num_classes: Number of output classes (default 5 for AAMI).
        input_length: Length of input ECG segment (default 200).
    """

    def __init__(self, num_classes: int = 5, input_length: int = 200):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1 → 32
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),

            # Block 2: 32 → 64
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),

            # Block 3: 64 → 128
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),

            # Block 4: 128 → 128
            nn.Conv1d(128, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),

            # Block 5: 128 → 64
            nn.Conv1d(128, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Dropout(0.3),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor, shape (batch, 1, 200).

        Returns:
            Logits, shape (batch, num_classes).
        """
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x


class ECGNetLite(nn.Module):
    """Lightweight ECG classifier using depthwise-separable convolutions.

    Designed for microcontroller deployment (<100KB model size).
    Uses depthwise separable convolutions to reduce parameters
    by ~8x compared to standard convolutions.

    Architecture:
        DW-Sep Conv(16) → DW-Sep Conv(32) → DW-Sep Conv(64)
        → GlobalAvgPool → FC(32) → FC(num_classes)

    Args:
        num_classes: Number of output classes (default 5 for AAMI).
        input_length: Length of input ECG segment (default 200).
    """

    def __init__(self, num_classes: int = 5, input_length: int = 200):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1 → 16
            DepthwiseSeparableConv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Block 2: 16 → 32
            DepthwiseSeparableConv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Block 3: 32 → 64
            DepthwiseSeparableConv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Dropout(0.2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor, shape (batch, 1, 200).

        Returns:
            Logits, shape (batch, num_classes).
        """
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Estimate model size in MB (FP32)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return param_bytes / (1024 * 1024)
