"""
TRUTHNET Phase 3 — Anatomical Face Region Extractor
Extracts anatomical regions (eyes, nose, mouth, forehead, cheeks, jawline, face boundary)
in aligned 224x224 coordinates, with boundary clipping, zero-size rejection,
and explicit unavailable status when no face is localized.
"""

from typing import Dict, Any, Tuple
import numpy as np


REGION_PROPORTIONS: Dict[str, Tuple[float, float, float, float]] = {
    "left_eye": (0.20, 0.24, 0.46, 0.42),
    "right_eye": (0.54, 0.24, 0.80, 0.42),
    "nose": (0.38, 0.38, 0.62, 0.64),
    "mouth": (0.30, 0.64, 0.70, 0.84),
    "forehead": (0.24, 0.08, 0.76, 0.24),
    "left_cheek": (0.16, 0.44, 0.38, 0.68),
    "right_cheek": (0.62, 0.44, 0.84, 0.68),
    "jawline": (0.18, 0.76, 0.82, 0.94),
    "face_boundary": (0.06, 0.06, 0.94, 0.96)
}


class FaceRegionExtractor:
    """Extracts and validates anatomical facial region boxes and crops."""

    def extract_regions(
        self,
        aligned_rgb: np.ndarray,
        face_detected: bool = True
    ) -> Dict[str, Any]:
        """
        Extracts anatomical regions clipped safely to aligned_rgb dimensions.
        Returns explicit 'unavailable' status for anatomical zones when no face was detected.
        """
        h, w = aligned_rgb.shape[:2]
        if h <= 0 or w <= 0:
            return {"status": "error", "regions": {}, "unavailable_regions": list(REGION_PROPORTIONS.keys())}

        if not face_detected:
            return {
                "status": "unavailable",
                "reason": "No face detected; anatomical region mapping skipped.",
                "regions": {},
                "unavailable_regions": list(REGION_PROPORTIONS.keys())
            }

        regions: Dict[str, Dict[str, Any]] = {}
        unavailable = []

        for name, (rx1, ry1, rx2, ry2) in REGION_PROPORTIONS.items():
            x1 = max(0, min(w - 1, int(round(rx1 * w))))
            y1 = max(0, min(h - 1, int(round(ry1 * h))))
            x2 = max(0, min(w, int(round(rx2 * w))))
            y2 = max(0, min(h, int(round(ry2 * h))))

            cw = x2 - x1
            ch = y2 - y1
            if cw <= 4 or ch <= 4:
                unavailable.append(name)
                continue

            regions[name] = {
                "bbox": (x1, y1, x2, y2),
                "width": cw,
                "height": ch,
                "area": cw * ch,
                "coordinate_source": "proportional_face_geometry"
            }

        return {
            "status": "success" if regions else "unavailable",
            "coordinate_source": "proportional_face_geometry",
            "regions": regions,
            "unavailable_regions": unavailable
        }
