"""
TRUTHNET Phase 7B — Multimodal Token Builder & Transformer
Builds modality-typed, availability-marked token sequences and processes them with
bidirectional cross-modal attention and transformer encoder blocks.
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn

from ml.multimodal_intelligence.cross_modal_attention import (
    BidirectionalCrossModalAttention,
    TimestampPositionalEncoding,
    CrossModalAttentionError,
)
from ml.multimodal_intelligence.feature_encoder import (
    IMAGE_FORENSIC_KEYS,
    VIDEO_FORENSIC_KEYS,
    AUDIO_FORENSIC_KEYS,
    SYNC_FORENSIC_KEYS,
)


class MultimodalTransformer(nn.Module):
    """
    Configurable Multimodal Transformer operating on Phase 7A feature dicts:
      - Modality-specific input projections (image, video, audio, synchronization)
      - Optional video temporal sequence projection + continuous timestamp encoding
      - Explicit modality type embeddings + availability state embeddings
      - Bidirectional visual<->audio cross-modal attention
      - Transformer encoder stack with safe all-masked row guards
      - Mask-aware pooling -> joint representation + classification logits
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.2,
        num_classes: int = 2,
        image_dim: int = len(IMAGE_FORENSIC_KEYS),
        video_dim: int = len(VIDEO_FORENSIC_KEYS),
        audio_dim: int = len(AUDIO_FORENSIC_KEYS),
        sync_dim: int = len(SYNC_FORENSIC_KEYS),
        temporal_frame_dim: int = 4,
        max_temporal_tokens: int = 64,
        sequence_overflow_policy: str = "error",
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise CrossModalAttentionError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        if sequence_overflow_policy not in ("error", "truncate"):
            raise CrossModalAttentionError(
                f"Invalid sequence_overflow_policy: '{sequence_overflow_policy}'"
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.max_temporal_tokens = max_temporal_tokens
        self.sequence_overflow_policy = sequence_overflow_policy

        # Modality input projections
        self.image_proj = nn.Sequential(nn.Linear(image_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.video_proj = nn.Sequential(nn.Linear(video_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.audio_proj = nn.Sequential(nn.Linear(audio_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.sync_proj = nn.Sequential(nn.Linear(sync_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.temporal_proj = nn.Sequential(nn.Linear(temporal_frame_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

        # Type embeddings: 0=image, 1=video, 2=audio, 3=sync, 4=temporal_frame
        self.modality_type_emb = nn.Embedding(5, embed_dim)
        # Availability embeddings: 0=missing/unavailable, 1=available
        self.availability_emb = nn.Embedding(2, embed_dim)
        self.timestamp_enc = TimestampPositionalEncoding(embed_dim=embed_dim)

        self.bi_cross_attn = BidirectionalCrossModalAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            ff_dim=ff_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    @staticmethod
    def _check_finite_dict(features: Dict[str, torch.Tensor]) -> None:
        for k, v in features.items():
            if not torch.isfinite(v).all():
                raise CrossModalAttentionError(f"Feature tensor '{k}' contains NaN or Inf.")

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        temporal_seq: Optional[torch.Tensor] = None,
        temporal_timestamps: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            features: dict with 'image', 'video', 'audio', 'synchronization' tensors (B, D_m)
            modality_mask: (B, 4) float/bool tensor [image, video, audio, sync]
            temporal_seq: optional (B, T, 4)
            temporal_timestamps: optional (B, T)
            temporal_mask: optional (B, T) bool
        """
        self._check_finite_dict(features)
        if modality_mask.ndim != 2 or modality_mask.shape[1] != 4:
            raise CrossModalAttentionError(f"modality_mask must be (B, 4), got {tuple(modality_mask.shape)}.")

        b = modality_mask.shape[0]
        if b == 0:
            raise CrossModalAttentionError("Batch size 0 is not supported.")
        device = modality_mask.device
        avail_bool = modality_mask > 0.5  # (B, 4)

        # Project static modality summary tokens -> (B, 1, D)
        img_tok = self.image_proj(features["image"]).unsqueeze(1)
        vid_tok = self.video_proj(features["video"]).unsqueeze(1)
        aud_tok = self.audio_proj(features["audio"]).unsqueeze(1)
        sync_tok = self.sync_proj(features["synchronization"]).unsqueeze(1)

        type_ids = torch.arange(4, device=device).unsqueeze(0).expand(b, 4)
        avail_ids = avail_bool.long()

        # Cross-modal visual <-> audio interaction using static summary tokens
        img_mask = avail_bool[:, 0:1]  # (B, 1)
        aud_mask = avail_bool[:, 2:3]  # (B, 1)
        img_tok, aud_tok, bi_diag = self.bi_cross_attn(
            visual_features=img_tok,
            audio_features=aud_tok,
            visual_mask=img_mask,
            audio_mask=aud_mask,
            return_attention=return_attention,
        )

        summary_tokens = torch.cat([img_tok, vid_tok, aud_tok, sync_tok], dim=1)  # (B, 4, D)
        summary_tokens = summary_tokens + self.modality_type_emb(type_ids) + self.availability_emb(avail_ids)
        # Zero out unavailable summary tokens so placeholder values do not leak
        summary_tokens = summary_tokens * avail_bool.unsqueeze(-1).float()

        tokens = [summary_tokens]
        valid_masks = [avail_bool]

        temporal_truncated = False
        if temporal_seq is not None and temporal_seq.shape[1] > 0:
            if not torch.isfinite(temporal_seq).all():
                raise CrossModalAttentionError("temporal_seq contains NaN or Inf.")
            if temporal_seq.shape[1] > self.max_temporal_tokens:
                if self.sequence_overflow_policy == "error":
                    raise CrossModalAttentionError(
                        f"temporal_seq length {temporal_seq.shape[1]} exceeds max_temporal_tokens ({self.max_temporal_tokens})."
                    )
                temporal_truncated = True
            t_len = min(temporal_seq.shape[1], self.max_temporal_tokens)
            t_seq = temporal_seq[:, :t_len, :]
            t_tok = self.temporal_proj(t_seq)
            if temporal_timestamps is not None:
                t_ts = temporal_timestamps[:, :t_len]
                t_tok = t_tok + self.timestamp_enc(t_ts)
            t_type = torch.full((b, t_len), 4, dtype=torch.long, device=device)
            t_valid = (
                temporal_mask[:, :t_len].bool()
                if temporal_mask is not None
                else torch.ones(b, t_len, dtype=torch.bool, device=device)
            )
            # Temporal tokens are only valid if video modality is marked available
            t_valid = t_valid & avail_bool[:, 1:2]
            t_tok = t_tok + self.modality_type_emb(t_type) + self.availability_emb(t_valid.long())
            t_tok = t_tok * t_valid.unsqueeze(-1).float()
            tokens.append(t_tok)
            valid_masks.append(t_valid)

        all_tokens = torch.cat(tokens, dim=1)  # (B, L, D)
        all_valid = torch.cat(valid_masks, dim=1)  # (B, L)

        row_has_any = all_valid.any(dim=1, keepdim=True)  # (B, 1)
        safe_valid = all_valid.clone()
        no_tok_rows = ~row_has_any.squeeze(1)
        if no_tok_rows.any():
            safe_valid[no_tok_rows, 0] = True

        encoded = self.transformer(all_tokens, src_key_padding_mask=~safe_valid)
        encoded = self.norm(encoded) * all_valid.unsqueeze(-1).float()

        counts = all_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = encoded.sum(dim=1) / counts
        pooled = pooled * row_has_any.float()

        logits = self.classifier(pooled)
        # Zero out logits for completely unavailable rows so downstream never treats them as real predictions
        logits = logits * row_has_any.float()

        return {
            "representation": pooled,
            "logits": logits,
            "is_available": row_has_any.squeeze(1),
            "valid_token_count": all_valid.sum(dim=1),
            "temporal_truncated": temporal_truncated,
            "attention_diagnostics": bi_diag,
        }
