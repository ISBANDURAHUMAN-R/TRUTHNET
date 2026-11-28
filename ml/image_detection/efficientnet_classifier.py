"""
TRUTHNET EfficientNet-B0 Deepfake Classifier
Implements an EfficientNet-B0 transfer learning architecture for binary image forensic classification.
Outputs raw 2-class logits (REAL = 0, FAKE = 1) without internal Softmax.
"""

import logging
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights

logger = logging.getLogger(__name__)

class EfficientNetB0Classifier(nn.Module):
    """
    Binary image deepfake classifier based on EfficientNet-B0.
    
    Architecture:
      Input (3, 224, 224)
      -> EfficientNet-B0 Feature Extractor
      -> Adaptive Avg Pooling (1280-dim)
      -> Dropout (configurable p)
      -> Linear Classification Layer (2 logits)
    """

    def __init__(
        self,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.pretrained = pretrained

        # 1. Load backbone with pretrained weights if permitted
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        try:
            self.backbone = models.efficientnet_b0(weights=weights)
        except Exception as e:
            logger.warning(
                f"Failed to download or load official pretrained weights ({e}). "
                "Falling back to uninitialized EfficientNet-B0 architecture."
            )
            self.backbone = models.efficientnet_b0(weights=None)
            self.pretrained = False

        # 2. Extract feature dimension from original classification head (1280)
        in_features = self.backbone.classifier[1].in_features

        # 3. Replace classification head with forensic 2-class output head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=in_features, out_features=num_classes)
        )

        # 4. Handle backbone freezing if requested
        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(self, trainable: bool = True):
        """Freezes or unfreezes all feature extraction parameters in the backbone."""
        for param in self.backbone.features.parameters():
            param.requires_grad = trainable

    def fine_tune_top_layers(self, num_blocks: int = 2):
        """
        Unfreezes the top N blocks of EfficientNet-B0 while keeping the earlier
        low-level feature layers frozen for stable fine-tuning.
        """
        # First freeze entire feature extractor
        self.set_backbone_trainable(False)

        # EfficientNet features is an nn.Sequential of 9 stages (0..8)
        total_stages = len(self.backbone.features)
        unfreeze_start = max(0, total_stages - num_blocks)

        for i in range(unfreeze_start, total_stages):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = True

        # Classifier head must always remain trainable
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning raw unnormalized 2-class logits.
        NOTE: CrossEntropyLoss applies LogSoftmax internally. No Softmax is applied here.
        """
        return self.backbone(x)

    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference helper computing normalized class probabilities:
        Shape: (batch_size, 2) where col 0 = P(REAL), col 1 = P(FAKE).
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)

    def get_config(self) -> Dict[str, Any]:
        """Returns architecture initialization metadata."""
        return {
            "model_name": "efficientnet_b0",
            "num_classes": self.num_classes,
            "dropout_rate": self.dropout_rate,
            "pretrained": self.pretrained,
            "input_resolution": (224, 224),
            "input_channels": 3
        }
