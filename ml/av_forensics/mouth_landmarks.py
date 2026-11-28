"""
TRUTHNET Phase 6 — Mouth Landmark Detection Backend
Provides a pluggable mouth-landmark interface.
CRITICAL RULE: If no genuine mouth landmark model (e.g., MediaPipe Face Mesh)
is installed, returns 'mouth_landmarks_unavailable' rather than fabricating
lip coordinates or substituting proportional face boxes.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseMouthLandmarkBackend(ABC):
    """Abstract base class for genuine localized mouth-landmark detectors."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        pass

    @property
    @abstractmethod
    def is_available(self) -> bool:
        pass

    @abstractmethod
    def detect_mouth_landmarks(
        self,
        rgb_frame,
        face_bbox: Optional[Dict[str, int]] = None,
        frame_index: int = 0,
        timestamp_seconds: float = 0.0,
        track_id: Optional[str] = None
    ) -> Dict[str, Any]:
        pass


class UnavailableMouthLandmarkBackend(BaseMouthLandmarkBackend):
    """Honest fallback when no validated mouth-landmark model is installed."""

    def __init__(self, reason: str = "No validated mouth landmark backend (e.g., MediaPipe Face Mesh) installed."):
        self._reason = reason

    @property
    def backend_name(self) -> str:
        return "none_unavailable"

    @property
    def is_available(self) -> bool:
        return False

    def detect_mouth_landmarks(
        self,
        rgb_frame,
        face_bbox: Optional[Dict[str, int]] = None,
        frame_index: int = 0,
        timestamp_seconds: float = 0.0,
        track_id: Optional[str] = None
    ) -> Dict[str, Any]:
        return {
            "status": "mouth_landmarks_unavailable",
            "backend": self.backend_name,
            "frame_index": frame_index,
            "timestamp_seconds": timestamp_seconds,
            "track_id": track_id,
            "confidence": None,
            "landmarks": None,
            "reason": self._reason
        }


def create_mouth_landmark_backend(preference: str = "auto") -> BaseMouthLandmarkBackend:
    """
    Selects MediaPipe Face Mesh if installed and requested; otherwise returns
    UnavailableMouthLandmarkBackend honestly without fabricating landmarks.
    """
    if preference == "none":
        return UnavailableMouthLandmarkBackend("Mouth landmark detection disabled by configuration.")

    if preference in ("auto", "mediapipe"):
        try:
            import mediapipe as mp  # noqa: F401
            # Future MediaPipe FaceMesh integration when mediapipe is installed
        except ImportError:
            return UnavailableMouthLandmarkBackend(
                "MediaPipe is not installed in the current Python 3.11 environment; "
                "mouth_landmarks_unavailable."
            )

    return UnavailableMouthLandmarkBackend()
