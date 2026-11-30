"""
TRUTHNET Phase 7 — Multimodal Intelligence Configuration
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any
import yaml


class MultimodalConfigError(ValueError):
    """Raised when MultimodalConfig contains invalid hyperparameters."""


@dataclass
class MultimodalConfig:
    # Feature dimensions
    image_forensic_dim: int = 16
    video_forensic_dim: int = 16
    audio_forensic_dim: int = 16
    sync_forensic_dim: int = 12

    # Learned encoder dimensions
    visual_embed_dim: int = 128
    audio_embed_dim: int = 128
    temporal_embed_dim: int = 128
    fusion_embed_dim: int = 128

    # Temporal sequence settings
    max_video_frames: int = 64
    temporal_encoder_type: str = "gru"  # "gru", "transformer"
    temporal_num_layers: int = 1
    temporal_dropout: float = 0.1

    # Attention & fusion settings
    num_attention_heads: int = 4
    transformer_num_layers: int = 2
    transformer_ff_dim: int = 256
    max_token_count: int = 128
    temporal_encoding_mode: str = "sinusoidal_timestamp"  # "sinusoidal_timestamp" | "sequence_only"
    return_attention_diagnostics: bool = False
    dropout_rate: float = 0.2
    num_classes: int = 2  # 0 = AUTHENTIC, 1 = MANIPULATED

    # Audio compatibility
    expected_sample_rate: int = 16000
    expected_n_mels: int = 80

    # Normalization & stability
    eps: float = 1e-6
    device: str = "cpu"
    seed: int = 42

    # Decision thresholds (configurable, not legal proof)
    authentic_threshold: float = 0.65
    manipulated_threshold: float = 0.65
    max_inconclusive_entropy: float = 0.60

    class_names: Tuple[str, str] = ("AUTHENTIC", "MANIPULATED")
    supported_modalities: Tuple[str, ...] = ("image", "video", "audio", "synchronization")
    sequence_overflow_policy: str = "error"  # "error" | "truncate"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.visual_embed_dim <= 0 or self.audio_embed_dim <= 0 or self.fusion_embed_dim <= 0:
            raise MultimodalConfigError("Embedding dimensions must be positive.")
        if self.num_attention_heads <= 0:
            raise MultimodalConfigError("num_attention_heads must be positive.")
        if self.fusion_embed_dim % self.num_attention_heads != 0:
            raise MultimodalConfigError(
                f"fusion_embed_dim ({self.fusion_embed_dim}) must be divisible by num_attention_heads ({self.num_attention_heads})."
            )
        if self.transformer_num_layers <= 0 or self.transformer_ff_dim <= 0:
            raise MultimodalConfigError("Transformer layers and ff_dim must be positive.")
        if not (0.0 <= self.dropout_rate < 1.0):
            raise MultimodalConfigError("dropout_rate must be in [0.0, 1.0).")
        if self.max_video_frames <= 0 or self.max_token_count <= 0:
            raise MultimodalConfigError("max_video_frames and max_token_count must be positive.")
        if self.temporal_encoding_mode not in ("sinusoidal_timestamp", "sequence_only"):
            raise MultimodalConfigError(f"Invalid temporal_encoding_mode: {self.temporal_encoding_mode}")
        if self.sequence_overflow_policy not in ("error", "truncate"):
            raise MultimodalConfigError(f"Invalid sequence_overflow_policy: {self.sequence_overflow_policy}")

    @classmethod
    def from_yaml(cls, path: str) -> "MultimodalConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        m = raw.get("model", {})
        r = raw.get("runtime", {})
        return cls(
            fusion_embed_dim=int(m.get("embed_dim", 128)),
            visual_embed_dim=int(m.get("embed_dim", 128)),
            audio_embed_dim=int(m.get("embed_dim", 128)),
            temporal_embed_dim=int(m.get("embed_dim", 128)),
            num_attention_heads=int(m.get("num_heads", 4)),
            transformer_num_layers=int(m.get("num_layers", 2)),
            transformer_ff_dim=int(m.get("ff_dim", 256)),
            dropout_rate=float(m.get("dropout_rate", 0.2)),
            num_classes=int(m.get("num_classes", 2)),
            max_video_frames=int(m.get("max_temporal_tokens", 64)),
            temporal_encoding_mode=str(m.get("temporal_encoding_mode", "sinusoidal_timestamp")),
            return_attention_diagnostics=bool(m.get("return_attention_diagnostics", False)),
            sequence_overflow_policy=str(m.get("sequence_overflow_policy", "error")),
            device=str(r.get("device", "cpu")),
            seed=int(r.get("seed", 42)),
        )

    def to_dict(self) -> Dict:
        return {
            "image_forensic_dim": self.image_forensic_dim,
            "video_forensic_dim": self.video_forensic_dim,
            "audio_forensic_dim": self.audio_forensic_dim,
            "sync_forensic_dim": self.sync_forensic_dim,
            "visual_embed_dim": self.visual_embed_dim,
            "audio_embed_dim": self.audio_embed_dim,
            "temporal_embed_dim": self.temporal_embed_dim,
            "fusion_embed_dim": self.fusion_embed_dim,
            "max_video_frames": self.max_video_frames,
            "temporal_encoder_type": self.temporal_encoder_type,
            "temporal_num_layers": self.temporal_num_layers,
            "temporal_dropout": self.temporal_dropout,
            "num_attention_heads": self.num_attention_heads,
            "transformer_num_layers": self.transformer_num_layers,
            "dropout_rate": self.dropout_rate,
            "num_classes": self.num_classes,
            "expected_sample_rate": self.expected_sample_rate,
            "expected_n_mels": self.expected_n_mels,
            "eps": self.eps,
            "device": self.device,
            "seed": self.seed,
            "authentic_threshold": self.authentic_threshold,
            "manipulated_threshold": self.manipulated_threshold,
            "max_inconclusive_entropy": self.max_inconclusive_entropy,
        }
