"""
TRUTHNET Grad-CAM Explainability Engine
Computes Gradient-weighted Class Activation Mapping (Grad-CAM) externally on Phase 2
EfficientNet-B0 models using PyTorch forward/backward hooks without altering model code.

SCIENTIFIC SAFEGUARD:
Grad-CAM visualizes where the neural network focused its attention. Model attention
maps must be clearly distinguished from verified forensic proof.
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
    Hooks into a target convolutional layer, computes class-specific gradients,
    and guarantees hook removal after execution to prevent memory leaks.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()

        # Default target layer for Phase 2 EfficientNetB0Classifier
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

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Tuple[int, int] = (224, 224)
    ) -> Tuple[np.ndarray, int, List[float]]:
        """
        Computes normalized Grad-CAM heatmap in [0.0, 1.0] of shape output_size (H, W).
        Returns: (heatmap_np, target_class_used, logits_list).
        """
        self._activations = None
        self._gradients = None

        fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

        try:
            # Ensure input tensor does not accumulate stale grads; enable grad for backward pass
            x = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)

            logits = self.model(x)
            if target_class is None:
                target_class = int(torch.argmax(logits, dim=1).item())

            score = logits[0, target_class]
            score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            # Global average pooling over spatial dimensions of gradients -> channel weights
            weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = torch.sum(weights * self._activations, dim=1, keepdim=True)  # (1, 1, h, w)
            cam = F.relu(cam)

            # Upsample to target resolution (224, 224)
            cam_resized = F.interpolate(
                cam, size=output_size, mode="bilinear", align_corners=False
            ).squeeze().cpu().numpy()

            # Normalize to [0.0, 1.0]
            cam_min = float(np.min(cam_resized))
            cam_max = float(np.max(cam_resized))
            if cam_max - cam_min > 1e-8:
                heatmap = (cam_resized - cam_min) / (cam_max - cam_min)
            else:
                heatmap = np.zeros(output_size, dtype=np.float32)

            return heatmap.astype(np.float32), target_class, [round(float(v), 4) for v in logits[0].detach().tolist()]

        finally:
            # Strictly clean up hooks and buffers to prevent memory leaks
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)
            self._activations = None
            self._gradients = None

    @staticmethod
    def attribute_regions(
        heatmap: np.ndarray,
        regions: Dict[str, Tuple[int, int, int, int]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Maps Grad-CAM activation intensities onto anatomical facial bounding boxes.
        Returns mean and max activation per region, sorted by mean activation descending.
        """
        attribution: Dict[str, Dict[str, float]] = {}
        for name, (x1, y1, x2, y2) in regions.items():
            patch = heatmap[y1:y2, x1:x2]
            if patch.size > 0:
                attribution[name] = {
                    "mean_activation": round(float(np.mean(patch)), 4),
                    "peak_activation": round(float(np.max(patch)), 4)
                }

        # Sort highest attention regions first
        sorted_attr = dict(
            sorted(attribution.items(), key=lambda kv: kv[1]["mean_activation"], reverse=True)
        )
        return sorted_attr

    @staticmethod
    def save_heatmap_overlay(
        rgb_image: np.ndarray,
        heatmap: np.ndarray,
        output_path: str,
        alpha: float = 0.45
    ) -> str:
        """
        Creates a Jet colormap overlay blended with the aligned RGB face image
        and saves it to output_path.
        """
        h, w = rgb_image.shape[:2]
        if heatmap.shape[:2] != (h, w):
            heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

        heatmap_uint8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
        colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

        blended = cv2.addWeighted(rgb_image, 1.0 - alpha, colored_rgb, alpha, 0)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
        return output_path
