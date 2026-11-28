"""
TRUTHNET Phase 3 — Face Alignment Engine
Performs reproducible affine rotation around the eye midpoint, preserves
the original image, records the 2x3 transformation matrix, and handles
missing eye landmarks gracefully without silent invalid alignment.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import cv2


class FaceAligner:
    """
    Normalizes detected faces into a consistent upright orientation (default 224x224)
    using eye-center landmarks when available, or clean bounding-box cropping as fallback.
    """

    def __init__(
        self,
        output_size: Tuple[int, int] = (224, 224),
        margin_ratio: float = 0.20,
        min_angle_deg: float = 1.0,
        max_angle_deg: float = 45.0
    ):
        self.output_size = output_size
        self.margin_ratio = margin_ratio
        self.min_angle_deg = min_angle_deg
        self.max_angle_deg = max_angle_deg

    def align(
        self,
        rgb_image: np.ndarray,
        face_bbox: Optional[Dict[str, int]],
        landmark_result: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Aligns and crops the detected face.
        Returns aligned_image (RGB), status, rotation_angle_deg, affine_matrix, and crop_bbox.
        """
        img_h, img_w = rgb_image.shape[:2]

        if face_bbox is None:
            resized = cv2.resize(rgb_image, self.output_size, interpolation=cv2.INTER_AREA)
            return {
                "status": "fallback_full_image",
                "aligned_image": resized,
                "rotation_applied": False,
                "rotation_angle_deg": 0.0,
                "affine_matrix": None,
                "crop_bbox": {"x1": 0, "y1": 0, "x2": img_w, "y2": img_h},
                "reason": "No face bounding box provided."
            }

        fx = int(face_bbox["x"])
        fy = int(face_bbox["y"])
        fw = int(face_bbox["width"])
        fh = int(face_bbox["height"])

        # Determine eye-line angle if both eye landmarks are available
        angle_deg = 0.0
        rotation_applied = False
        affine_matrix = None
        working_img = rgb_image

        geom = (landmark_result or {}).get("geometry", {})
        left_eye = geom.get("left_eye_center")
        right_eye = geom.get("right_eye_center")
        reason = None

        if left_eye is not None and right_eye is not None:
            dx = float(right_eye[0] - left_eye[0])
            dy = float(right_eye[1] - left_eye[1])
            if abs(dx) > 1e-3:
                angle_deg = float(np.degrees(np.arctan2(dy, dx)))
                if self.min_angle_deg <= abs(angle_deg) <= self.max_angle_deg:
                    eye_midpoint = (
                        (left_eye[0] + right_eye[0]) / 2.0,
                        (left_eye[1] + right_eye[1]) / 2.0
                    )
                    mat = cv2.getRotationMatrix2D(eye_midpoint, angle_deg, 1.0)
                    working_img = cv2.warpAffine(
                        rgb_image, mat, (img_w, img_h),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
                    )
                    affine_matrix = mat.tolist()
                    rotation_applied = True
                elif abs(angle_deg) > self.max_angle_deg:
                    reason = f"Angle {angle_deg:.2f} deg exceeds max alignment threshold ({self.max_angle_deg} deg); skipped rotation."
        else:
            reason = "Eye landmarks unavailable; cropped without rotation."

        mx = int(fw * self.margin_ratio)
        my = int(fh * self.margin_ratio)
        x1 = max(0, fx - mx)
        y1 = max(0, fy - my)
        x2 = min(img_w, fx + fw + mx)
        y2 = min(img_h, fy + fh + my)

        crop = working_img[y1:y2, x1:x2]
        if crop.size == 0:
            crop = rgb_image
            x1, y1, x2, y2 = 0, 0, img_w, img_h

        aligned = cv2.resize(crop, self.output_size, interpolation=cv2.INTER_AREA)

        return {
            "status": "aligned" if rotation_applied else "cropped_unrotated",
            "aligned_image": aligned,
            "rotation_applied": rotation_applied,
            "rotation_angle_deg": round(angle_deg, 2),
            "affine_matrix": affine_matrix,
            "crop_bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "output_size": list(self.output_size),
            "reason": reason
        }
