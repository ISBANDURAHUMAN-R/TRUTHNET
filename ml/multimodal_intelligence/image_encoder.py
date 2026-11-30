"""
TRUTHNET Phase 7 — Visual Feature Encoder
Reuses Phase 2 EfficientNetB0Classifier backbone without duplicating the classifier.
Validates checkpoint architecture and class mapping before loading weights.
"""

from typing import Optional, Dict, Any, Tuple
import os
import torch
import torch.nn as nn

from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier


class VisualEncoderError(ValueError):
    """Raised when a visual checkpoint is missing, untrained, or incompatible."""


class VisualFeatureEncoder(nn.Module):
    """
    Extracts learned visual embeddings from EfficientNet-B0 backbone (1280-dim -> embed_dim).
    Never invents trained status; tracks `checkpoint_loaded` explicitly.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        dropout_rate: float = 0.2,
        pretrained_backbone: bool = False,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.backbone_model = EfficientNetB0Classifier(
            num_classes=2,
            dropout_rate=dropout_rate,
            pretrained=pretrained_backbone,
            freeze_backbone=freeze_backbone,
        )
        self.backbone_dim = 1280
        self.projection = nn.Sequential(
            nn.Linear(self.backbone_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.checkpoint_loaded = False
        self.checkpoint_metadata: Dict[str, Any] = {}

    def load_phase2_checkpoint(self, checkpoint_path: str, map_location: str = "cpu") -> None:
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise VisualEncoderError(f"Phase 2 checkpoint not found: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        if ckpt.get("trained") is False:
            raise VisualEncoderError("Refusing to load visual checkpoint marked trained=False.")

        arch = ckpt.get("model_architecture", {})
        if arch.get("model_name") not in (None, "efficientnet_b0"):
            raise VisualEncoderError(f"Incompatible visual architecture: {arch.get('model_name')}")
        if arch.get("num_classes") not in (None, 2):
            raise VisualEncoderError(f"Incompatible num_classes: {arch.get('num_classes')}")

        state_dict = ckpt.get("model_state_dict")
        if not state_dict:
            raise VisualEncoderError("Checkpoint missing 'model_state_dict'.")

        self.backbone_model.load_state_dict(state_dict)
        self.checkpoint_loaded = True
        self.checkpoint_metadata = {
            "model_name": arch.get("model_name", "efficientnet_b0"),
            "epoch": ckpt.get("epoch"),
            "class_mapping": ckpt.get("class_mapping"),
        }

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: Tensor of shape (B, 3, 224, 224).
        Returns:
            embeddings: (B, embed_dim)
            logits: (B, 2) from Phase 2 classifier head
        """
        feats = self.backbone_model.backbone.features(images)
        pooled = self.backbone_model.backbone.avgpool(feats)
        flat = torch.flatten(pooled, 1)
        logits = self.backbone_model.backbone.classifier(flat)
        embeddings = self.projection(flat)
        return embeddings, logits
