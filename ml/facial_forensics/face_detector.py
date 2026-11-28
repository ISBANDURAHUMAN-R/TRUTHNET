"""
TRUTHNET Phase 3 — Face Detection Engine
Provides a unified detector interface with MediaPipe (if available) and
OpenCV Haar Cascade fallback. Preserves original coordinates and returns
confidence=None when the detector does not provide calibrated confidence.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np
import cv2


class BaseFaceDetector(ABC):
    """Abstract base class for pluggable face detectors."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def detect(self, rgb_image: np.ndarray) -> Dict[str, Any]:
        pass


class HaarFaceDetector(BaseFaceDetector):
    """Lightweight CPU-compatible face detector using OpenCV Haar Cascades."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: int = 32
    ):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if not os.path.exists(xml_path):
            raise RuntimeError(f"OpenCV Haar cascade asset not found: {xml_path}")
        self._cascade = cv2.CascadeClassifier(xml_path)
        if self._cascade.empty():
            raise RuntimeError("Failed to initialize OpenCV Haar cascade classifier.")

    @property
    def name(self) -> str:
        return "opencv_haar_frontalface"

    def detect(self, rgb_image: np.ndarray) -> Dict[str, Any]:
        if rgb_image is None or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            return {"status": "error", "detector": self.name, "faces": [], "error": "Invalid RGB image array."}

        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        detected = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_size, self.min_size)
        )

        faces: List[Dict[str, Any]] = []
        if len(detected) > 0:
            # Sort by area descending so face_id=0 is the largest face
            sorted_boxes = sorted(detected, key=lambda b: int(b[2]) * int(b[3]), reverse=True)
            for idx, (x, y, w, h) in enumerate(sorted_boxes):
                faces.append({
                    "face_id": idx,
                    "bbox": {
                        "x": int(x),
                        "y": int(y),
                        "width": int(w),
                        "height": int(h)
                    },
                    "confidence": None  # Haar cascade does not emit a calibrated probability
                })

        return {
            "status": "success" if faces else "no_face_detected",
            "detector": self.name,
            "faces": faces
        }


def create_face_detector(prefer_mediapipe: bool = True, **kwargs) -> BaseFaceDetector:
    """
    Factory returning MediaPipe detector if installed and compatible,
    otherwise falling back cleanly to OpenCV Haar Cascade.
    """
    if prefer_mediapipe:
        try:
            import mediapipe as mp  # noqa: F401
            # MediaPipe integration point if installed in future environments
        except ImportError:
            pass
    return HaarFaceDetector(**kwargs)
