"""
TRUTHNET Phase 7 — Video Temporal Encoder
Encodes variable-length frame feature sequences while preserving frame ordering,
timestamps, and explicit padding masks. Safe when entire sequences are masked.
"""

from typing import Optional, Tuple
import math
import torch
import torch.nn as nn


class VideoTemporalEncoder(nn.Module):
    """
    Configurable temporal sequence encoder ("gru" or "transformer") for frame-level evidence.
    """

    def __init__(
        self,
        input_dim: int = 4,
        embed_dim: int = 128,
        encoder_type: str = "gru",
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if encoder_type not in ("gru", "transformer"):
            raise ValueError(f"Unsupported temporal encoder_type: '{encoder_type}'")

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.encoder_type = encoder_type

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim + 1, embed_dim),  # +1 for normalized timestamp delta/position
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        if encoder_type == "gru":
            self.temporal = nn.GRU(
                input_size=embed_dim,
                hidden_size=embed_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 2,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.temporal = nn.TransformerEncoder(layer, num_layers=num_layers)

        self.out_norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _normalize_timestamps(timestamps: Optional[torch.Tensor], batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        if timestamps is None:
            pos = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(0).expand(batch_size, seq_len)
            denom = max(1.0, float(seq_len - 1))
            return (pos / denom).unsqueeze(-1)
        ts = timestamps.float()
        t_min = ts.min(dim=1, keepdim=True).values
        t_max = ts.max(dim=1, keepdim=True).values
        span = (t_max - t_min).clamp(min=1e-6)
        return ((ts - t_min) / span).unsqueeze(-1)

    def forward(
        self,
        frame_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        timestamps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            frame_features: (B, T, input_dim)
            valid_mask: Optional boolean mask (B, T), True = valid frame, False = padded.
            timestamps: Optional (B, T) frame timestamps in seconds.
        Returns:
            pooled: (B, embed_dim)
            seq_out: (B, T, embed_dim)
        """
        b, t, _ = frame_features.shape
        if t == 0:
            zeros_pooled = torch.zeros(b, self.embed_dim, device=frame_features.device, dtype=frame_features.dtype)
            zeros_seq = torch.zeros(b, 0, self.embed_dim, device=frame_features.device, dtype=frame_features.dtype)
            return zeros_pooled, zeros_seq

        if valid_mask is None:
            mask = torch.ones(b, t, dtype=torch.bool, device=frame_features.device)
        else:
            mask = valid_mask.bool()

        ts_feat = self._normalize_timestamps(timestamps, b, t, frame_features.device)
        x = torch.cat([frame_features, ts_feat], dim=-1)
        x = self.input_proj(x)

        if self.encoder_type == "gru":
            seq_out, _ = self.temporal(x)
        else:
            # Ensure at least one token is unmasked per row to prevent NaN in PyTorch TransformerEncoder
            has_valid = mask.any(dim=1, keepdim=True)
            safe_key_padding = torch.where(has_valid, ~mask, torch.zeros_like(mask))
            seq_out = self.temporal(x, src_key_padding_mask=safe_key_padding)

        seq_out = self.out_norm(seq_out)
        mask_f = mask.unsqueeze(-1).float()
        seq_out = seq_out * mask_f

        counts = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = seq_out.sum(dim=1) / counts
        # Zero out rows with zero valid frames
        row_valid = mask.any(dim=1, keepdim=True).float()
        pooled = pooled * row_valid
        return pooled, seq_out
