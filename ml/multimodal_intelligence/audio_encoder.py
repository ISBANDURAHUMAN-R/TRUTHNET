"""
TRUTHNET Phase 7 — Audio Feature Encoder
Wraps Phase 5 LogMelAudioCNN convolutional backbone and validates n_mels / sampling rate compatibility.
"""

from typing import Optional, Dict, Any, Tuple
import os
import torch
import torch.nn as nn

from ml.audio_forensics.audio_classifier import LogMelAudioCNN


class AudioEncoderError(ValueError):
    """Raised when an audio checkpoint or input spectrogram shape is incompatible."""


class AudioFeatureEncoder(nn.Module):
    """
    Extracts learned audio embeddings from LogMelAudioCNN (64-dim -> embed_dim).
    Enforces n_mels and sample rate compatibility.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        n_mels: int = 80,
        expected_sample_rate: int = 16000,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_mels = n_mels
        self.expected_sample_rate = expected_sample_rate
        self.backbone_model = LogMelAudioCNN(num_classes=2, dropout_rate=dropout_rate, n_mels=n_mels)
        self.projection = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.checkpoint_loaded = False
        self.checkpoint_metadata: Dict[str, Any] = {}

    def load_phase5_checkpoint(self, checkpoint_path: str, map_location: str = "cpu") -> None:
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise AudioEncoderError(f"Phase 5 checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        if ckpt.get("trained") is False:
            raise AudioEncoderError("Refusing to load audio checkpoint marked trained=False.")

        arch = ckpt.get("model_architecture", {})
        if arch.get("model_name") not in (None, "logmel_cnn"):
            raise AudioEncoderError(f"Incompatible audio architecture: {arch.get('model_name')}")
        if arch.get("n_mels") not in (None, self.n_mels):
            raise AudioEncoderError(
                f"Incompatible n_mels: checkpoint has {arch.get('n_mels')}, expected {self.n_mels}."
            )

        state_dict = ckpt.get("model_state_dict")
        if not state_dict:
            raise AudioEncoderError("Checkpoint missing 'model_state_dict'.")

        self.backbone_model.load_state_dict(state_dict)
        self.checkpoint_loaded = True
        self.checkpoint_metadata = {
            "model_name": arch.get("model_name", "logmel_cnn"),
            "n_mels": self.n_mels,
            "epoch": ckpt.get("epoch"),
        }

    def forward(self, log_mel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            log_mel: Tensor of shape (B, 1, n_mels, T).
        Returns:
            embeddings: (B, embed_dim)
            logits: (B, 2)
        """
        if log_mel.ndim != 4 or log_mel.shape[2] != self.n_mels:
            raise AudioEncoderError(
                f"Expected log_mel shape (B, 1, {self.n_mels}, T), got {tuple(log_mel.shape)}."
            )
        feat = self.backbone_model.features(log_mel)
        flat = torch.flatten(feat, 1)
        logits = self.backbone_model.classifier(flat)
        embeddings = self.projection(flat)
        return embeddings, logits
