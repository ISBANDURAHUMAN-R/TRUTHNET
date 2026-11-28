"""
TRUTHNET Phase 3 — Facial Landmark & Geometric Analyzer
Extracts available facial landmarks (eyes via OpenCV cascade, geometric estimates
where fine mesh is unavailable), preserves original & normalized coordinates,
and computes geometric descriptors without treating asymmetry as manipulation.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import cv2


ANATOMICAL_LANDMARK_KEYS = [
    "left_eye",
    "right_eye",
    "left_eyebrow",
    "right_eyebrow",
    "nose_bridge",
    "nose_tip",
    "mouth",
    "upper_lip",
    "lower_lip",
    "jawline",
    "face_boundary"
]


class FacialLandmarkExtractor:
    """
    Extracts facial landmarks and geometric measurements within a detected face bbox.
    Marks landmarks unavailable when the active detector cannot localize them.
    """

    def __init__(self):
        eye_xml = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
        self._eye_cascade = cv2.CascadeClassifier(eye_xml) if os.path.exists(eye_xml) else None

    def extract(self, rgb_image: np.ndarray, face_bbox: Dict[str, int]) -> Dict[str, Any]:
        """
        Extracts available landmarks for a single face bounding box in original image coordinates.
        """
        img_h, img_w = rgb_image.shape[:2]
        fx = max(0, int(face_bbox["x"]))
        fy = max(0, int(face_bbox["y"]))
        fw = min(img_w - fx, int(face_bbox["width"]))
        fh = min(img_h - fy, int(face_bbox["height"]))

        if fw <= 0 or fh <= 0:
            return {
                "status": "error",
                "source": "none",
                "landmarks": {},
                "unavailable_landmarks": list(ANATOMICAL_LANDMARK_KEYS),
                "geometry": {},
                "completeness": 0.0
            }

        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        landmarks: Dict[str, Any] = {}
        unavailable: List[str] = []

        # 1. Detect eyes in upper 60% of face bounding box
        left_eye_center: Optional[Tuple[int, int]] = None
        right_eye_center: Optional[Tuple[int, int]] = None

        if self._eye_cascade is not None and not self._eye_cascade.empty():
            roi_h = max(1, int(fh * 0.60))
            face_upper = gray[fy:fy + roi_h, fx:fx + fw]
            detected_eyes = self._eye_cascade.detectMultiScale(
                face_upper, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10)
            )
            if len(detected_eyes) >= 2:
                top_two = sorted(detected_eyes, key=lambda e: int(e[2]) * int(e[3]), reverse=True)[:2]
                top_two = sorted(top_two, key=lambda e: int(e[0]))
                lx, ly, lw, lh = [int(v) for v in top_two[0]]
                rx, ry, rw, rh = [int(v) for v in top_two[1]]
                left_eye_center = (
                    min(img_w - 1, max(0, fx + lx + lw // 2)),
                    min(img_h - 1, max(0, fy + ly + lh // 2))
                )
                right_eye_center = (
                    min(img_w - 1, max(0, fx + rx + rw // 2)),
                    min(img_h - 1, max(0, fy + ry + rh // 2))
                )

        if left_eye_center is not None and right_eye_center is not None:
            landmarks["left_eye"] = {
                "x": left_eye_center[0],
                "y": left_eye_center[1],
                "norm_x": round(left_eye_center[0] / max(1, img_w), 4),
                "norm_y": round(left_eye_center[1] / max(1, img_h), 4),
                "source": "opencv_haar_eye"
            }
            landmarks["right_eye"] = {
                "x": right_eye_center[0],
                "y": right_eye_center[1],
                "norm_x": round(right_eye_center[0] / max(1, img_w), 4),
                "norm_y": round(right_eye_center[1] / max(1, img_h), 4),
                "source": "opencv_haar_eye"
            }
        else:
            unavailable.extend(["left_eye", "right_eye"])

        # Fine-grained mesh points are unavailable without a 68/468-point mesh model
        for key in ANATOMICAL_LANDMARK_KEYS:
            if key not in landmarks and key not in unavailable:
                unavailable.append(key)

        # Geometric measurements
        interocular_dist: Optional[float] = None
        eye_line_angle_deg: Optional[float] = None
        symmetry_ratio: Optional[float] = None

        if left_eye_center is not None and right_eye_center is not None:
            dx = float(right_eye_center[0] - left_eye_center[0])
            dy = float(right_eye_center[1] - left_eye_center[1])
            interocular_dist = round(float(np.sqrt(dx * dx + dy * dy)), 2)
            if abs(dx) > 1e-3:
                eye_line_angle_deg = round(float(np.degrees(np.arctan2(dy, dx))), 2)

            face_mid_x = fx + fw / 2.0
            left_dist = abs(face_mid_x - left_eye_center[0])
            right_dist = abs(right_eye_center[0] - face_mid_x)
            if max(left_dist, right_dist) > 1e-3:
                symmetry_ratio = round(min(left_dist, right_dist) / max(left_dist, right_dist), 4)

        aspect_ratio = round(fw / max(1.0, float(fh)), 4)
        completeness = round(len(landmarks) / len(ANATOMICAL_LANDMARK_KEYS), 4)

        return {
            "status": "partial" if unavailable else "success",
            "source": "opencv_haar_eye",
            "landmarks": landmarks,
            "unavailable_landmarks": unavailable,
            "completeness": completeness,
            "geometry": {
                "left_eye_center": left_eye_center,
                "right_eye_center": right_eye_center,
                "interocular_distance_px": interocular_dist,
                "eye_line_angle_deg": eye_line_angle_deg,
                "face_aspect_ratio": aspect_ratio,
                "eye_horizontal_symmetry_ratio": symmetry_ratio,
                "note": "Geometric measurements are descriptive only; natural asymmetry is not evidence of manipulation."
            }
        }
