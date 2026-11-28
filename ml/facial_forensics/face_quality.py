"""
TRUTHNET Phase 3 — Face Quality Assessment
Evaluates resolution, blur, brightness, landmark completeness, and face visibility
before detailed forensic analysis. Thresholds are configurable engineering heuristics,
not universal scientific standards.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import cv2

from ml.facial_forensics.config import FacialForensicsConfig


class FaceQualityAssessor:
    """Assesses input and facial crop quality, emitting explicit limitations."""

    def __init__(self, config: Optional[FacialForensicsConfig] = None):
        self.config = config or FacialForensicsConfig()

    def assess(
        self,
        rgb_image: np.ndarray,
        face_bbox: Optional[Dict[str, int]],
        landmark_completeness: float = 0.0
    ) -> Dict[str, Any]:
        """
        Evaluates image and face quality.
        Status is one of: 'suitable', 'limited_quality', 'insufficient_quality', 'no_face_detected'.
        """
        img_h, img_w = rgb_image.shape[:2]
        limitations: List[str] = []

        gray_full = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        full_blur_var = round(float(cv2.Laplacian(gray_full, cv2.CV_64F).var()), 4)
        full_brightness = round(float(np.mean(gray_full)), 2)

        if face_bbox is None:
            return {
                "status": "no_face_detected",
                "image_resolution": [img_w, img_h],
                "face_resolution": None,
                "blur_laplacian_variance": full_blur_var,
                "mean_brightness": full_brightness,
                "landmark_completeness": 0.0,
                "limitations": ["No frontal face detected in image."]
            }

        fw = int(face_bbox["width"])
        fh = int(face_bbox["height"])
        fx = max(0, int(face_bbox["x"]))
        fy = max(0, int(face_bbox["y"]))

        face_roi = gray_full[fy:min(img_h, fy + fh), fx:min(img_w, fx + fw)]
        face_blur_var = round(float(cv2.Laplacian(face_roi, cv2.CV_64F).var()), 4) if face_roi.size > 0 else 0.0
        face_brightness = round(float(np.mean(face_roi)), 2) if face_roi.size > 0 else 0.0

        severe = False
        if min(img_w, img_h) < self.config.min_image_resolution:
            limitations.append(f"Low image resolution ({img_w}x{img_h} < {self.config.min_image_resolution}px).")
            severe = True

        if min(fw, fh) < self.config.min_face_resolution:
            limitations.append(f"Small face region ({fw}x{fh} < {self.config.min_face_resolution}px).")
            severe = True

        if face_blur_var < self.config.min_blur_laplacian_var:
            limitations.append(f"High blur / low sharpness (Laplacian var={face_blur_var:.2f} < {self.config.min_blur_laplacian_var}).")

        if face_brightness < self.config.min_brightness or face_brightness > self.config.max_brightness:
            limitations.append(f"Suboptimal lighting (mean brightness={face_brightness:.1f}).")

        if landmark_completeness < self.config.min_landmark_completeness:
            limitations.append(f"Partial landmark coverage (completeness={landmark_completeness:.2f}).")

        if severe:
            status = "insufficient_quality"
        elif limitations:
            status = "limited_quality"
        else:
            status = "suitable"

        return {
            "status": status,
            "image_resolution": [img_w, img_h],
            "face_resolution": [fw, fh],
            "blur_laplacian_variance": face_blur_var,
            "mean_brightness": face_brightness,
            "landmark_completeness": landmark_completeness,
            "limitations": limitations
        }
