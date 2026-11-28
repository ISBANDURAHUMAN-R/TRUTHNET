"""
TRUTHNET Facial Landmark & Anatomical Region Extractor
Provides face detection, eye-line affine alignment, and anatomical region
bounding boxes (eyes, nose, mouth, jawline boundary) in normalized 224x224 space.
Uses OpenCV Haar cascades with optional MediaPipe upgrade and graceful no-face fallback.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import cv2
from PIL import Image, ImageOps


class FacialLandmarkExtractor:
    """
    Extracts face bounding boxes, eye alignment angles, and anatomical sub-regions
    for downstream artifact analysis and Grad-CAM regional attribution.
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        face_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        eye_xml = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")

        self.face_cascade = cv2.CascadeClassifier(face_xml) if os.path.exists(face_xml) else None
        self.eye_cascade = cv2.CascadeClassifier(eye_xml) if os.path.exists(eye_xml) else None

    def load_rgb(self, image_path: str) -> np.ndarray:
        """Loads an image path into an RGB uint8 numpy array with EXIF orientation applied."""
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            return np.array(img.convert("RGB"))

    def detect_faces_and_eyes(self, rgb_image: np.ndarray) -> Dict[str, Any]:
        """
        Detects faces and eye pairs in an RGB image.
        Returns primary face box (largest face), all face boxes, and eye centers if found.
        """
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        faces: List[Tuple[int, int, int, int]] = []

        if self.face_cascade is not None:
            detected = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32)
            )
            if len(detected) > 0:
                faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detected]

        if not faces:
            return {
                "faces_detected": 0,
                "face_boxes": [],
                "primary_face": None,
                "eyes": [],
                "alignment_angle_deg": 0.0
            }

        # Select largest detected face as primary subject
        primary = max(faces, key=lambda b: b[2] * b[3])
        fx, fy, fw, fh = primary

        eyes: List[Tuple[int, int]] = []
        angle_deg = 0.0

        if self.eye_cascade is not None:
            face_roi_gray = gray[fy:fy + int(fh * 0.6), fx:fx + fw]
            detected_eyes = self.eye_cascade.detectMultiScale(
                face_roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(12, 12)
            )
            if len(detected_eyes) >= 2:
                # Pick two largest eye detections sorted left-to-right
                sorted_eyes = sorted(detected_eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
                sorted_eyes = sorted(sorted_eyes, key=lambda e: e[0])
                for (ex, ey, ew, eh) in sorted_eyes:
                    eyes.append((int(fx + ex + ew // 2), int(fy + ey + eh // 2)))

                # Compute inter-ocular tilt angle
                dx = eyes[1][0] - eyes[0][0]
                dy = eyes[1][1] - eyes[0][1]
                if abs(dx) > 1e-3:
                    angle_deg = float(np.degrees(np.arctan2(dy, dx)))

        return {
            "faces_detected": len(faces),
            "face_boxes": faces,
            "primary_face": primary,
            "eyes": eyes,
            "alignment_angle_deg": round(angle_deg, 2)
        }

    def align_and_crop_face(
        self,
        rgb_image: np.ndarray,
        detection: Dict[str, Any],
        margin_ratio: float = 0.2
    ) -> Tuple[np.ndarray, bool]:
        """
        Applies affine rotation alignment (if eyes detected and tilt > 1 deg)
        and crops the primary face with margin, resizing to self.target_size.
        Falls back to full-image resize when no face is detected.
        Returns (aligned_rgb_224, face_found_bool).
        """
        h_img, w_img, _ = rgb_image.shape
        primary = detection.get("primary_face")

        if primary is None:
            resized = cv2.resize(rgb_image, self.target_size, interpolation=cv2.INTER_AREA)
            return resized, False

        fx, fy, fw, fh = primary
        angle = detection.get("alignment_angle_deg", 0.0)

        working_img = rgb_image
        if abs(angle) > 1.0 and abs(angle) < 45.0:
            center = (fx + fw / 2.0, fy + fh / 2.0)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            working_img = cv2.warpAffine(
                rgb_image, rot_mat, (w_img, h_img),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )

        mx = int(fw * margin_ratio)
        my = int(fh * margin_ratio)
        x1 = max(0, fx - mx)
        y1 = max(0, fy - my)
        x2 = min(w_img, fx + fw + mx)
        y2 = min(h_img, fy + fh + my)

        crop = working_img[y1:y2, x1:x2]
        if crop.size == 0:
            crop = rgb_image

        aligned = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)
        return aligned, True

    def get_anatomical_regions(self, face_found: bool = True) -> Dict[str, Tuple[int, int, int, int]]:
        """
        Returns proportional anatomical bounding boxes (x1, y1, x2, y2) in target_size (224x224)
        coordinates for an aligned frontal face crop.
        """
        w, h = self.target_size
        if not face_found:
            # Generic spatial quadrants when no face is localized
            return {
                "center_subject": (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)),
                "perimeter_background": (0, 0, w, h)
            }

        return {
            "left_eye": (int(w * 0.20), int(h * 0.24), int(w * 0.46), int(h * 0.42)),
            "right_eye": (int(w * 0.54), int(h * 0.24), int(w * 0.80), int(h * 0.42)),
            "nose": (int(w * 0.38), int(h * 0.38), int(w * 0.62), int(h * 0.64)),
            "mouth": (int(w * 0.30), int(h * 0.64), int(w * 0.70), int(h * 0.84)),
            "jawline_boundary": (int(w * 0.12), int(h * 0.72), int(w * 0.88), int(h * 0.96)),
            "forehead_cheeks": (int(w * 0.22), int(h * 0.12), int(w * 0.78), int(h * 0.62))
        }

    def draw_landmarks_overlay(
        self,
        aligned_rgb: np.ndarray,
        regions: Dict[str, Tuple[int, int, int, int]],
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """Draws anatomical region overlays onto the aligned 224x224 face image."""
        canvas = aligned_rgb.copy()
        for name, (x1, y1, x2, y2) in regions.items():
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 212, 255), 1)
            cv2.putText(
                canvas, name, (x1 + 2, max(10, y1 + 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 212, 255), 1, cv2.LINE_AA
            )

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

        return canvas
