"""
TRUTHNET Phase 5 — Audio Deepfake Baseline Architecture
Lightweight 2D CNN operating over 80-channel Log-Mel Spectrograms (B, 1, 80, T).
Task labels: BONAFIDE = 0, SPOOF = 1. Outputs raw 2-class logits.
"""

from typing import Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogMelAudioCNN(nn.Module):
    """
    CPU-compatible 2D convolutional baseline for Log-Mel spectrogram anti-spoofing.
    Uses AdaptiveAvgPool2d to handle variable segment frame lengths cleanly.
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.3, n_mels: int = 80):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.n_mels = n_mels

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw unnormalized logits of shape (B, 2)."""
        feat = self.features(x)
        flat = torch.flatten(feat, 1)
        return self.classifier(flat)

    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=1)

    def get_config(self) -> Dict[str, Any]:
        return {
            "model_name": "logmel_cnn",
            "num_classes": self.num_classes,
            "dropout_rate": self.dropout_rate,
            "n_mels": self.n_mels,
            "label_mapping": {"BONAFIDE": 0, "SPOOF": 1}
        }
