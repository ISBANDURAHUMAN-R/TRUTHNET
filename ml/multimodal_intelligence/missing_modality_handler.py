"""
TRUTHNET Phase 7C — Missing Modality Handler
Ensures unavailable modalities are strictly zeroed and masked before fusion,
and detects fully unavailable samples.
"""

from typing import Dict, Tuple
import torch


class MissingModalityHandler:
    """Applies strict availability masking to modality feature dictionaries."""

    MODALITY_ORDER: Tuple[str, ...] = ("image", "video", "audio", "synchronization")

    @classmethod
    def sanitize_and_mask(
        cls,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Returns:
            masked_features: dict with unavailable modalities strictly zeroed
            avail_bool: (B, 4) boolean tensor
            row_has_any: (B,) boolean tensor
        """
        avail_bool = modality_mask > 0.5
        masked: Dict[str, torch.Tensor] = {}
        for idx, mod in enumerate(cls.MODALITY_ORDER):
            t = features[mod]
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite values in modality '{mod}'.")
            masked[mod] = t * avail_bool[:, idx : idx + 1].float()
        row_has_any = avail_bool.any(dim=1)
        return masked, avail_bool, row_has_any
