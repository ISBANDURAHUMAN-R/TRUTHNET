"""
TRUTHNET Phase 3 — Facial Boundary Artifact Analysis
Measures LAB color consistency, histogram divergence (Bhattacharyya distance),
and Sobel boundary-to-interior gradient ratio R_g.
Exploratory statistical indicator only; not proof of manipulation.
"""

from typing import Dict, Any, Tuple
import numpy as np
import cv2


class BoundaryAnalyzer:
    """Analyzes color and gradient discontinuities between facial interior and boundary bands."""

    def analyze(self, aligned_rgb: np.ndarray, eps: float = 1e-5) -> Dict[str, Any]:
        if aligned_rgb is None or aligned_rgb.ndim != 3 or aligned_rgb.shape[0] < 16 or aligned_rgb.shape[1] < 16:
            return {
                "status": "unavailable",
                "color_consistency": {"mean_lab_distance": None, "histogram_divergence": None},
                "gradient_analysis": {"boundary_mean": None, "interior_mean": None, "boundary_gradient_ratio": None},
                "limitations": ["Input crop too small or invalid for boundary analysis."]
            }

        h, w = aligned_rgb.shape[:2]
        center = (w // 2, h // 2)

        # Interior mask (central face oval)
        interior_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(interior_mask, center, (int(w * 0.28), int(h * 0.34)), 0, 0, 360, 255, -1)

        # Outer perimeter mask
        outer_ring = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(outer_ring, center, (int(w * 0.44), int(h * 0.48)), 0, 0, 360, 255, -1)
        outer_mask = cv2.subtract(outer_ring, interior_mask)

        # Seam band mask along blending boundary
        seam_outer = np.zeros((h, w), dtype=np.uint8)
        seam_inner = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(seam_outer, center, (int(w * 0.32), int(h * 0.38)), 0, 0, 360, 255, -1)
        cv2.ellipse(seam_inner, center, (int(w * 0.24), int(h * 0.30)), 0, 0, 360, 255, -1)
        boundary_mask = cv2.subtract(seam_outer, seam_inner)

        if not np.any(interior_mask > 0) or not np.any(outer_mask > 0) or not np.any(boundary_mask > 0):
            return {
                "status": "unavailable",
                "color_consistency": {"mean_lab_distance": None, "histogram_divergence": None},
                "gradient_analysis": {"boundary_mean": None, "interior_mean": None, "boundary_gradient_ratio": None},
                "limitations": ["Failed to construct valid interior/boundary masks."]
            }

        # 1. Color consistency in CIELAB
        lab = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        in_px = lab[interior_mask > 0]
        out_px = lab[outer_mask > 0]
        mean_lab_distance = round(float(np.linalg.norm(in_px.mean(axis=0) - out_px.mean(axis=0))), 4)

        # Histogram divergence on L channel using Bhattacharyya distance in [0, 1]
        h_in = cv2.calcHist([lab], [0], interior_mask, [32], [0, 256])
        h_out = cv2.calcHist([lab], [0], outer_mask, [32], [0, 256])
        cv2.normalize(h_in, h_in, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(h_out, h_out, alpha=1.0, norm_type=cv2.NORM_L1)
        hist_div = round(float(cv2.compareHist(h_in, h_out, cv2.HISTCMP_BHATTACHARYYA)), 4)

        # 2. Sobel gradient magnitude analysis
        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)

        boundary_mean = float(grad_mag[boundary_mask > 0].mean())
        interior_mean = float(grad_mag[interior_mask > 0].mean())
        ratio_rg = boundary_mean / (interior_mean + eps)

        return {
            "status": "success",
            "color_consistency": {
                "mean_lab_distance": mean_lab_distance,
                "histogram_divergence": hist_div
            },
            "gradient_analysis": {
                "boundary_mean": round(boundary_mean, 4),
                "interior_mean": round(interior_mean, 4),
                "boundary_gradient_ratio": round(ratio_rg, 4)
            },
            "limitations": [
                "Exploratory statistical indicator; not proof of manipulation.",
                "Natural lighting gradients, hair occlusion, and facial shadows affect boundary color and Sobel ratios."
            ]
        }
