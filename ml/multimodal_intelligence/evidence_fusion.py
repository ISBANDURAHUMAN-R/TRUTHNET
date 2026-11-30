"""
TRUTHNET Phase 7C — Reliability-Aware Multimodal Evidence Fusion & Configurable Loss
Combines modality projections, bidirectional cross-attention, quality-aware gating,
availability masking, and optional auxiliary modality heads.
"""

from typing import Dict, Any, Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.multimodal_intelligence.cross_modal_attention import BidirectionalCrossModalAttention
from ml.multimodal_intelligence.missing_modality_handler import MissingModalityHandler
from ml.multimodal_intelligence.feature_encoder import (
    IMAGE_FORENSIC_KEYS,
    VIDEO_FORENSIC_KEYS,
    AUDIO_FORENSIC_KEYS,
    SYNC_FORENSIC_KEYS,
)


class ReliabilityAwareMultimodalFusion(nn.Module):
    """
    Learned multimodal fusion with:
      1. Modality-specific projections
      2. Bidirectional visual<->audio cross-attention
      3. Quality-aware learnable gating strictly masked by modality availability
      4. Joint classification head + optional auxiliary modality heads
    Unavailable modalities have zero weight and cannot influence the prediction.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        num_classes: int = 2,
        image_dim: int = len(IMAGE_FORENSIC_KEYS),
        video_dim: int = len(VIDEO_FORENSIC_KEYS),
        audio_dim: int = len(AUDIO_FORENSIC_KEYS),
        sync_dim: int = len(SYNC_FORENSIC_KEYS),
        use_auxiliary_heads: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.use_auxiliary_heads = use_auxiliary_heads

        self.proj = nn.ModuleDict({
            "image": nn.Sequential(nn.Linear(image_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU()),
            "video": nn.Sequential(nn.Linear(video_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU()),
            "audio": nn.Sequential(nn.Linear(audio_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU()),
            "synchronization": nn.Sequential(nn.Linear(sync_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU()),
        })

        self.bi_attn = BidirectionalCrossModalAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )

        # Quality-aware gate: takes modality embedding + optional scalar quality -> scalar logit
        self.gate_nets = nn.ModuleDict({
            mod: nn.Sequential(
                nn.Linear(embed_dim + 1, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            for mod in MissingModalityHandler.MODALITY_ORDER
        })

        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

        if use_auxiliary_heads:
            self.aux_heads = nn.ModuleDict({
                mod: nn.Linear(embed_dim, num_classes)
                for mod in MissingModalityHandler.MODALITY_ORDER
            })
        else:
            self.aux_heads = None

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        quality_scores: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        **_: Any,
    ) -> Dict[str, Any]:
        masked_feats, avail_bool, row_has_any = MissingModalityHandler.sanitize_and_mask(
            features, modality_mask
        )
        b = modality_mask.shape[0]
        device = modality_mask.device

        if quality_scores is None:
            q_scores = avail_bool.float()
        else:
            q_scores = torch.clamp(quality_scores.float(), 0.0, 1.0) * avail_bool.float()

        embs = {
            mod: self.proj[mod](masked_feats[mod]) * avail_bool[:, idx : idx + 1].float()
            for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER)
        }

        # Bidirectional visual <-> audio interaction
        img_upd, aud_upd, bi_diag = self.bi_attn(
            visual_features=embs["image"].unsqueeze(1),
            audio_features=embs["audio"].unsqueeze(1),
            visual_mask=avail_bool[:, 0:1],
            audio_mask=avail_bool[:, 2:3],
            return_attention=return_attention,
        )
        embs["image"] = img_upd.squeeze(1) * avail_bool[:, 0:1].float()
        embs["audio"] = aud_upd.squeeze(1) * avail_bool[:, 2:3].float()

        # Masked softmax gating over available modalities
        gate_logits: List[torch.Tensor] = []
        stacked_embs: List[torch.Tensor] = []
        for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER):
            q_col = q_scores[:, idx : idx + 1]
            g_in = torch.cat([embs[mod], q_col], dim=-1)
            gate_logits.append(self.gate_nets[mod](g_in))
            stacked_embs.append(embs[mod])

        gate_tensor = torch.cat(gate_logits, dim=-1)  # (B, 4)
        emb_stack = torch.stack(stacked_embs, dim=1)  # (B, 4, D)

        # Mask unavailable modalities with -1e9 before softmax (guard all-unavailable rows)
        safe_avail = avail_bool.clone()
        no_mod = ~row_has_any
        if no_mod.any():
            safe_avail[no_mod, 0] = True
        masked_gate_logits = gate_tensor.masked_fill(~safe_avail, -1e9)
        fusion_weights = F.softmax(masked_gate_logits, dim=-1) * avail_bool.float()

        fused = (emb_stack * fusion_weights.unsqueeze(-1)).sum(dim=1)
        fused = self.fusion_norm(fused) * row_has_any.unsqueeze(-1).float()
        logits = self.classifier(fused) * row_has_any.unsqueeze(-1).float()

        aux_logits = None
        if self.aux_heads is not None:
            aux_logits = {
                mod: self.aux_heads[mod](embs[mod]) * avail_bool[:, idx : idx + 1].float()
                for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER)
            }

        return {
            "representation": fused,
            "logits": logits,
            "is_available": row_has_any,
            "fusion_weights": fusion_weights,
            "auxiliary_logits": aux_logits,
            "attention_diagnostics": bi_diag,
        }


class MultimodalFusionLoss(nn.Module):
    """Configurable loss combining primary CrossEntropyLoss and optional auxiliary modality losses."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        aux_loss_weight: float = 0.2,
    ):
        super().__init__()
        self.aux_loss_weight = float(aux_loss_weight)
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(
        self,
        outputs: Dict[str, Any],
        labels: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = outputs["logits"]
        is_avail = outputs.get("is_available")
        if is_avail is not None and is_avail.any():
            primary = self.ce(logits[is_avail], labels[is_avail])
        else:
            primary = self.ce(logits, labels)

        total = primary
        aux_logits = outputs.get("auxiliary_logits")
        if aux_logits is not None and modality_mask is not None and self.aux_loss_weight > 0.0:
            avail_bool = modality_mask > 0.5
            aux_losses = []
            for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER):
                mod_mask = avail_bool[:, idx]
                if mod_mask.any() and mod in aux_logits:
                    aux_losses.append(self.ce(aux_logits[mod][mod_mask], labels[mod_mask]))
            if aux_losses:
                total = total + self.aux_loss_weight * (sum(aux_losses) / len(aux_losses))
        return total
