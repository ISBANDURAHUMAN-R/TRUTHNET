"""
TRUTHNET Phase 7B — Cross-Attention Fusion Model Wrapper
Combines BidirectionalCrossModalAttention and TemporalCrossModalAttention with a
classification head for Phase 7B/7C experiments.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from ml.multimodal_intelligence.cross_modal_attention import (
    BidirectionalCrossModalAttention,
    TemporalCrossModalAttention,
)
from ml.multimodal_intelligence.feature_encoder import (
    IMAGE_FORENSIC_KEYS,
    AUDIO_FORENSIC_KEYS,
)


class CrossAttentionFusionModel(nn.Module):
    """Compact cross-attention fusion model operating on visual, audio, and temporal inputs."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        num_classes: int = 2,
        image_dim: int = len(IMAGE_FORENSIC_KEYS),
        audio_dim: int = len(AUDIO_FORENSIC_KEYS),
        temporal_frame_dim: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_proj = nn.Sequential(nn.Linear(image_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.audio_proj = nn.Sequential(nn.Linear(audio_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.temporal_proj = nn.Sequential(nn.Linear(temporal_frame_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

        self.bi_attn = BidirectionalCrossModalAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )
        self.temporal_attn = TemporalCrossModalAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        temporal_seq: Optional[torch.Tensor] = None,
        temporal_timestamps: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Dict[str, Any]:
        avail = modality_mask > 0.5
        img_tok = self.image_proj(features["image"]).unsqueeze(1)
        aud_tok = self.audio_proj(features["audio"]).unsqueeze(1)

        img_upd, aud_upd, bi_diag = self.bi_attn(
            visual_features=img_tok,
            audio_features=aud_tok,
            visual_mask=avail[:, 0:1],
            audio_mask=avail[:, 2:3],
            return_attention=return_attention,
        )
        img_vec = img_upd.squeeze(1) * avail[:, 0:1].float()
        aud_vec = aud_upd.squeeze(1) * avail[:, 2:3].float()

        b = modality_mask.shape[0]
        if temporal_seq is not None and temporal_seq.shape[1] > 0:
            t_emb = self.temporal_proj(temporal_seq)
            t_valid = (
                temporal_mask.bool() & avail[:, 1:2]
                if temporal_mask is not None
                else avail[:, 1:2].expand(b, temporal_seq.shape[1])
            )
            t_out, t_meta = self.temporal_attn(
                visual_seq=t_emb,
                audio_seq=aud_upd,
                visual_timestamps=temporal_timestamps,
                audio_timestamps=None,
                visual_mask=t_valid,
                audio_mask=avail[:, 2:3],
                return_attention=return_attention,
            )
            t_counts = t_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            temp_vec = (t_out * t_valid.unsqueeze(-1).float()).sum(dim=1) / t_counts
            temp_vec = temp_vec * t_valid.any(dim=1, keepdim=True).float()
        else:
            temp_vec = torch.zeros(b, self.embed_dim, device=modality_mask.device)
            t_meta = {"alignment_mode": "unavailable", "attention_weights": None}

        joint = torch.cat([img_vec, aud_vec, temp_vec], dim=-1)
        is_avail = avail[:, :3].any(dim=1)
        logits = self.classifier(joint) * is_avail.unsqueeze(-1).float()

        return {
            "representation": joint,
            "logits": logits,
            "is_available": is_avail,
            "attention_diagnostics": {"bidirectional": bi_diag, "temporal": t_meta} if return_attention else None,
        }
