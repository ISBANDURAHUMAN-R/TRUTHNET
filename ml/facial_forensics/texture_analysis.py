"""
TRUTHNET Phase 3 — Texture & Sharpness Consistency Analysis
Calculates region-wise Laplacian variance and disparity metric D_t across
valid anatomical regions. Exploratory indicator only.
"""

from typing import Dict, Any, Tuple
import numpy as np
import cv2


class TextureAnalyzer:
    """Measures local sharpness and texture variance disparity across facial regions."""

    def analyze(
        self,
        aligned_rgb: np.ndarray,
        regions: Dict[str, Dict[str, Any]],
        eps: float = 1e-5
    ) -> Dict[str, Any]:
        if aligned_rgb is None or aligned_rgb.ndim != 3:
            return {
                "status": "unavailable",
                "region_laplacian_variance": {},
                "unavailable_regions": [],
                "texture_variance_disparity": None,
                "limitations": ["Invalid input image for texture analysis."]
            }

        if not regions:
            return {
                "status": "unavailable",
                "region_laplacian_variance": {},
                "unavailable_regions": [],
                "texture_variance_disparity": None,
                "limitations": ["No valid anatomical regions available for texture comparison."]
            }

        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)

        region_vars: Dict[str, float] = {}
        unavailable: list = []

        for name, info in regions.items():
            bbox = info.get("bbox") if isinstance(info, dict) else info
            if not bbox or len(bbox) != 4:
                unavailable.append(name)
                continue
            x1, y1, x2, y2 = bbox
            patch = lap[y1:y2, x1:x2]
            if patch.size == 0 or (x2 - x1) <= 4 or (y2 - y1) <= 4:
                unavailable.append(name)
                continue
            region_vars[name] = round(float(np.var(patch)), 4)

        if len(region_vars) >= 2:
            vals = list(region_vars.values())
            mean_v = float(np.mean(vals))
            disparity = round(float((max(vals) - min(vals)) / (mean_v + eps)), 4)
        else:
            disparity = 0.0

        return {
            "status": "success" if region_vars else "unavailable",
            "region_laplacian_variance": region_vars,
            "unavailable_regions": unavailable,
            "texture_variance_disparity": disparity,
            "limitations": [
                "Exploratory texture indicator; differing regional sharpness does not prove a deepfake.",
                "Shallow depth-of-field, natural skin smoothness, and motion blur affect Laplacian variance."
            ]
        }
