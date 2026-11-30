"""
TRUTHNET Phase 7B — Cross-Modal Attention Modules
Implements batch-first PyTorch MultiheadAttention blocks, Bidirectional Visual<->Audio
Cross-Modal Attention, and Timestamp-Aware Temporal Cross-Modal Attention with safe
handling for missing modalities, unequal sequence lengths, and fully masked rows.
"""

from typing import Optional, Tuple, Dict, Any
import math
import torch
import torch.nn as nn


class CrossModalAttentionError(ValueError):
    """Raised when attention inputs have invalid dimensions, NaN/Inf, or incompatible masks."""


def _validate_tensor_3d(tensor: torch.Tensor, name: str, expected_dim: Optional[int] = None) -> None:
    if tensor.ndim != 3:
        raise CrossModalAttentionError(f"{name} must be 3D (B, L, D), got shape {tuple(tensor.shape)}.")
    if tensor.shape[0] == 0:
        raise CrossModalAttentionError(f"{name} cannot have batch size 0.")
    if not torch.isfinite(tensor).all():
        raise CrossModalAttentionError(f"{name} contains NaN or Inf values.")
    if expected_dim is not None and tensor.shape[2] != expected_dim:
        raise CrossModalAttentionError(
            f"{name} embedding dim {tensor.shape[2]} does not match expected {expected_dim}."
        )


def _validate_mask_2d(mask: Optional[torch.Tensor], batch_size: int, seq_len: int, name: str) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if mask.ndim != 2 or mask.shape != (batch_size, seq_len):
        raise CrossModalAttentionError(
            f"{name} must have shape ({batch_size}, {seq_len}), got {tuple(mask.shape)}."
        )
    return mask.bool()


class TimestampPositionalEncoding(nn.Module):
    """Continuous sinusoidal encoding over timestamps (in seconds) or sequence indices."""

    def __init__(self, embed_dim: int, max_timescale: float = 1000.0):
        super().__init__()
        if embed_dim % 2 != 0:
            raise CrossModalAttentionError(f"embed_dim ({embed_dim}) must be even for sinusoidal encoding.")
        self.embed_dim = embed_dim
        self.max_timescale = max_timescale
        half = embed_dim // 2
        inv_freq = torch.exp(
            torch.arange(half, dtype=torch.float32) * (-math.log(max_timescale) / max(1, half - 1))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: (B, L) float tensor of timestamps or sequence positions.
        Returns:
            (B, L, embed_dim)
        """
        if positions.ndim != 2:
            raise CrossModalAttentionError(f"positions must be 2D (B, L), got {tuple(positions.shape)}.")
        if not torch.isfinite(positions).all():
            raise CrossModalAttentionError("positions contains NaN or Inf values.")
        angles = positions.float().unsqueeze(-1) * self.inv_freq.to(positions.device).view(1, 1, -1)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class CrossModalAttention(nn.Module):
    """
    Reusable batch-first cross-attention block:
      Query: (B, Lq, D), Key: (B, Lk, D), Value: (B, Lk, D) -> Output: (B, Lq, D).
    Safely guards fully-masked key rows so MultiheadAttention never produces NaNs.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        ff_dim: Optional[int] = None,
        use_ffn: bool = True,
    ):
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0:
            raise CrossModalAttentionError("embed_dim and num_heads must be positive integers.")
        if embed_dim % num_heads != 0:
            raise CrossModalAttentionError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_ffn = use_ffn

        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)

        if use_ffn:
            hidden = ff_dim or (embed_dim * 2)
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, embed_dim),
                nn.Dropout(dropout),
            )
            self.norm2 = nn.LayerNorm(embed_dim)
        else:
            self.ffn = None
            self.norm2 = None

    def forward(
        self,
        query_features: torch.Tensor,
        key_features: torch.Tensor,
        value_features: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        key_valid_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _validate_tensor_3d(query_features, "query_features", self.embed_dim)
        _validate_tensor_3d(key_features, "key_features", self.embed_dim)
        _validate_tensor_3d(value_features, "value_features", self.embed_dim)

        b, lq, d = query_features.shape
        bk, lk, _ = key_features.shape
        bv, lv, _ = value_features.shape
        if bk != b or bv != b:
            raise CrossModalAttentionError("Batch sizes of query, key, and value must match.")
        if lk != lv:
            raise CrossModalAttentionError("Key and value sequence lengths must match.")

        q_valid = _validate_mask_2d(query_mask, b, lq, "query_mask")
        k_valid = _validate_mask_2d(key_valid_mask, b, lk, "key_valid_mask")

        if lq == 0 or lk == 0:
            out = query_features if q_valid is None else query_features * q_valid.unsqueeze(-1).float()
            return out, None

        if k_valid is None:
            k_valid = torch.ones(b, lk, dtype=torch.bool, device=query_features.device)

        row_has_key = k_valid.any(dim=1, keepdim=True)  # (B, 1)
        # Unmask index 0 temporarily for rows with zero valid keys to avoid NaN softmax in MHA
        safe_k_valid = k_valid.clone()
        no_key_rows = ~row_has_key.squeeze(1)
        if no_key_rows.any():
            safe_k_valid[no_key_rows, 0] = True

        key_padding_mask = ~safe_k_valid  # PyTorch MHA: True means ignore

        attn_out, attn_weights = self.mha(
            query=query_features,
            key=key_features,
            value=value_features,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=True,
        )

        # Zero out attention contribution for rows that had no valid keys
        attn_out = attn_out * row_has_key.unsqueeze(-1).float()
        x = self.norm1(query_features + self.dropout1(attn_out))

        if self.use_ffn and self.ffn is not None and self.norm2 is not None:
            x = self.norm2(x + self.ffn(x))

        if q_valid is not None:
            x = x * q_valid.unsqueeze(-1).float()

        if return_attention and attn_weights is not None:
            attn_weights = attn_weights * row_has_key.unsqueeze(-1).float()
            return x, attn_weights
        return x, None


class BidirectionalCrossModalAttention(nn.Module):
    """
    Bidirectional Visual <-> Audio cross-modal attention.
    Preserves separate visual and audio representations.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1, ff_dim: Optional[int] = None):
        super().__init__()
        self.vis_to_aud = CrossModalAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, ff_dim=ff_dim, use_ffn=True
        )
        self.aud_to_vis = CrossModalAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, ff_dim=ff_dim, use_ffn=True
        )

    def forward(
        self,
        visual_features: torch.Tensor,
        audio_features: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
        updated_visual, w_v2a = self.vis_to_aud(
            query_features=visual_features,
            key_features=audio_features,
            value_features=audio_features,
            query_mask=visual_mask,
            key_valid_mask=audio_mask,
            return_attention=return_attention,
        )
        updated_audio, w_a2v = self.aud_to_vis(
            query_features=audio_features,
            key_features=visual_features,
            value_features=visual_features,
            query_mask=audio_mask,
            key_valid_mask=visual_mask,
            return_attention=return_attention,
        )
        diagnostics = None
        if return_attention:
            diagnostics = {
                "visual_to_audio_weights": w_v2a,
                "audio_to_visual_weights": w_a2v,
                "note": "Attention weights show learned feature weighting, not causal proof.",
            }
        return updated_visual, updated_audio, diagnostics


class TemporalCrossModalAttention(nn.Module):
    """
    Timestamp-aware cross-modal attention between variable-length temporal visual sequences
    and audio sequences of unequal lengths.
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.pos_encoder = TimestampPositionalEncoding(embed_dim=embed_dim)
        self.cross_attn = CrossModalAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, use_ffn=True
        )

    def forward(
        self,
        visual_seq: torch.Tensor,
        audio_seq: torch.Tensor,
        visual_timestamps: Optional[torch.Tensor] = None,
        audio_timestamps: Optional[torch.Tensor] = None,
        visual_mask: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        _validate_tensor_3d(visual_seq, "visual_seq", self.embed_dim)
        _validate_tensor_3d(audio_seq, "audio_seq", self.embed_dim)

        b, tv, _ = visual_seq.shape
        _, ta, _ = audio_seq.shape

        if visual_timestamps is not None and audio_timestamps is not None:
            v_pos = self.pos_encoder(visual_timestamps)
            a_pos = self.pos_encoder(audio_timestamps)
            alignment_mode = "timestamp_encoded"
        else:
            v_idx = torch.arange(tv, dtype=torch.float32, device=visual_seq.device).unsqueeze(0).expand(b, tv)
            a_idx = torch.arange(ta, dtype=torch.float32, device=audio_seq.device).unsqueeze(0).expand(b, ta)
            v_pos = self.pos_encoder(v_idx)
            a_pos = self.pos_encoder(a_idx)
            alignment_mode = "sequence_level"

        v_enc = visual_seq + v_pos
        a_enc = audio_seq + a_pos

        out, weights = self.cross_attn(
            query_features=v_enc,
            key_features=a_enc,
            value_features=a_enc,
            query_mask=visual_mask,
            key_valid_mask=audio_mask,
            return_attention=return_attention,
        )
        meta: Dict[str, Any] = {
            "alignment_mode": alignment_mode,
            "attention_weights": weights if return_attention else None,
        }
        return out, meta
