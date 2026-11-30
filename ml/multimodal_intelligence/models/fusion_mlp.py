"""
TRUTHNET Phase 7C — Baseline Fusion MLP
Compact, reproducible MLP baseline combining masked modality features, availability masks,
and optional quality indicators for fair comparison against attention-based fusion.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from ml.multimodal_intelligence.feature_encoder import (
    IMAGE_FORENSIC_KEYS,
    VIDEO_FORENSIC_KEYS,
    AUDIO_FORENSIC_KEYS,
    SYNC_FORENSIC_KEYS,
)


class BaselineFusionMLP(nn.Module):
    """Reproducible baseline MLP over concatenated, availability-masked modality vectors."""

    def __init__(
        self,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        num_classes: int = 2,
        image_dim: int = len(IMAGE_FORENSIC_KEYS),
        video_dim: int = len(VIDEO_FORENSIC_KEYS),
        audio_dim: int = len(AUDIO_FORENSIC_KEYS),
        sync_dim: int = len(SYNC_FORENSIC_KEYS),
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        total_in = image_dim + video_dim + audio_dim + sync_dim + 4  # +4 for modality_mask

        self.net = nn.Sequential(
            nn.Linear(total_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        **_: Any,
    ) -> Dict[str, Any]:
        avail = (modality_mask > 0.5).float()
        # Strictly zero unavailable modality inputs before concatenation
        img = features["image"] * avail[:, 0:1]
        vid = features["video"] * avail[:, 1:2]
        aud = features["audio"] * avail[:, 2:3]
        syn = features["synchronization"] * avail[:, 3:4]

        x = torch.cat([img, vid, aud, syn, avail], dim=-1)
        rep = self.net(x)
        is_avail = avail.sum(dim=1) > 0
        rep = rep * is_avail.unsqueeze(-1).float()
        logits = self.classifier(rep) * is_avail.unsqueeze(-1).float()

        return {
            "representation": rep,
            "logits": logits,
            "is_available": is_avail,
        }
