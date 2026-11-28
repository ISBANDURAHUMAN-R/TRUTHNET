"""
TRUTHNET Phase 3 — Grad-CAM Explainability Engine
Computes Gradient-weighted Class Activation Mapping (Grad-CAM) externally on Phase 2
EfficientNet-B0 models using PyTorch forward/backward hooks without altering model code.

SCIENTIFIC SAFEGUARD:
Grad-CAM identifies image regions that influenced the selected classifier logit.
It does not establish physical manipulation or pixel-level forgery proof.
"""

import os
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    External Grad-CAM explainer for PyTorch CNN classifiers.
    Verifies target layer, captures activations/gradients via hooks,
    and guarantees hook cleanup in a finally block.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None, target_layer_name: str = "backbone.features[-1]"):
        self.model = model
        self.target_layer_name = target_layer_name

        if target_layer is None:
            if hasattr(model, "backbone") and hasattr(model.backbone, "features"):
                self.target_layer = model.backbone.features[-1]
            else:
                raise ValueError("Target convolutional layer must be provided for non-EfficientNet models.")
        else:
            self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

    def _forward_hook(self, module, inputs, output):
        self._activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Tuple[int, int] = (224, 224),
        eps: float = 1e-8
    ) -> Dict[str, Any]:
        """
        Executes Grad-CAM and returns normalized heatmap + full metadata.
        Preserves model training/eval mode and cleans up all hooks in finally.
        """
        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None

        fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

        try:
            x = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)

            logits = self.model(x)
            if target_class is None:
                target_class = int(torch.argmax(logits, dim=1).item())

            if target_class not in (0, 1):
                raise ValueError(f"Invalid target_class={target_class}. Expected 0 (REAL) or 1 (FAKE).")

            score = logits[0, target_class]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            # Global average pooling over spatial dimensions of gradients
            weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
            cam = F.relu(cam)

            cam_resized = F.interpolate(
                cam, size=output_size, mode="bilinear", align_corners=False
            ).squeeze().cpu().numpy()

            cam_min = float(np.min(cam_resized))
            cam_max = float(np.max(cam_resized))
            if cam_max - cam_min > eps:
                heatmap = (cam_resized - cam_min) / (cam_max - cam_min + eps)
            else:
                heatmap = np.zeros(output_size, dtype=np.float32)

            heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
            model_cfg = getattr(self.model, "get_config", lambda: {})()

            return {
                "status": "success",
                "heatmap": heatmap,
                "target_class_id": target_class,
                "target_class": "FAKE" if target_class == 1 else "REAL",
                "peak_activation": round(float(np.max(heatmap)), 4),
                "mean_activation": round(float(np.mean(heatmap)), 4),
                "heatmap_shape": list(heatmap.shape),
                "target_layer": self.target_layer_name,
                "model_id": model_cfg.get("model_name", "efficientnet_b0"),
                "raw_logits": [round(float(v), 4) for v in logits[0].detach().tolist()]
            }

        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)
            self._activations = None
            self._gradients = None
            if was_training:
                self.model.train()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Tuple[int, int] = (224, 224)
    ) -> Tuple[np.ndarray, int, List[float]]:
        """Convenience wrapper returning (heatmap, target_class_id, raw_logits)."""
        res = self.explain(input_tensor=input_tensor, target_class=target_class, output_size=output_size)
        return res["heatmap"], res["target_class_id"], res["raw_logits"]
