"""
TRUTHNET Phase 4 — Frame Quality Assessment
Evaluates blur, brightness, contrast, resolution, and decode status before
expensive neural inference. Skipped/unusable frames remain visible in reports.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import cv2

from ml.video_forensics.config import VideoForensicsConfig


class FrameQualityAssessor:
    """Assesses individual video frame quality with explainable numerical metrics."""

    def __init__(self, config: Optional[VideoForensicsConfig] = None):
        self.config = config or VideoForensicsConfig()

    def assess(self, frame_record: Dict[str, Any]) -> Dict[str, Any]:
        if not frame_record.get("decode_ok", False) or frame_record.get("rgb_array") is None:
            return {
                "status": "decode_error",
                "blur_laplacian_var": None,
                "mean_brightness": None,
                "contrast_std": None,
                "resolution": [frame_record.get("width"), frame_record.get("height")],
                "reasons": ["Frame failed to decode from video stream."]
            }

        rgb = frame_record["rgb_array"]
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        blur_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 4)
        brightness = round(float(np.mean(gray)), 2)
        contrast = round(float(np.std(gray)), 2)

        reasons: List[str] = []
        severe = False

        if min(w, h) < self.config.min_frame_resolution:
            reasons.append(f"Resolution too small ({w}x{h} < {self.config.min_frame_resolution}px).")
            severe = True

        if blur_var < self.config.min_blur_laplacian_var:
            reasons.append(f"High blur / low sharpness (Laplacian var={blur_var:.2f}).")

        if brightness < self.config.min_brightness:
            reasons.append(f"Underexposed frame (mean brightness={brightness:.1f}).")
        elif brightness > self.config.max_brightness:
            reasons.append(f"Overexposed frame (mean brightness={brightness:.1f}).")

        if contrast < self.config.min_contrast_std:
            reasons.append(f"Very low contrast (std={contrast:.1f}).")

        if severe:
            status = "unusable"
        elif reasons:
            status = "low_quality"
        else:
            status = "usable"

        return {
            "status": status,
            "blur_laplacian_var": blur_var,
            "mean_brightness": brightness,
            "contrast_std": contrast,
            "resolution": [int(w), int(h)],
            "reasons": reasons
        }
