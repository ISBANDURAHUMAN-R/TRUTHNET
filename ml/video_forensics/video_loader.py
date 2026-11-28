"""
TRUTHNET Phase 4 — Video Loader & Validator
Validates video existence, extension, readability, and provides safe
streaming access via OpenCV without loading entire videos into memory.
"""

import os
from contextlib import contextmanager
from typing import Generator
import cv2

from ml.video_forensics.config import SUPPORTED_VIDEO_EXTENSIONS


class VideoLoadError(Exception):
    """Raised when a video file is missing, unsupported, empty, or unreadable."""
    pass


class VideoLoader:
    """Validates and streams video files safely using OpenCV."""

    @staticmethod
    def validate_path(video_path: str) -> str:
        if not video_path or not isinstance(video_path, str):
            raise VideoLoadError("Invalid video path provided.")
        if not os.path.exists(video_path):
            raise VideoLoadError(f"Video file not found: {os.path.basename(video_path)}")
        if not os.path.isfile(video_path):
            raise VideoLoadError(f"Video path is not a regular file: {os.path.basename(video_path)}")

        ext = os.path.splitext(video_path)[1].lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise VideoLoadError(
                f"Unsupported video format '{ext}'. Supported: {SUPPORTED_VIDEO_EXTENSIONS}"
            )

        if os.path.getsize(video_path) == 0:
            raise VideoLoadError(f"Video file is empty (0 bytes): {os.path.basename(video_path)}")

        return video_path

    @classmethod
    def validate_readable(cls, video_path: str) -> None:
        """Verifies the video container can be opened and at least one frame can be decoded."""
        cls.validate_path(video_path)
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise VideoLoadError(f"Failed to open video stream (missing codec or corrupt): {os.path.basename(video_path)}")
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                raise VideoLoadError(f"Video stream contains no decodable frames: {os.path.basename(video_path)}")
        finally:
            cap.release()

    @classmethod
    @contextmanager
    def open_stream(cls, video_path: str) -> Generator[cv2.VideoCapture, None, None]:
        """Context manager guaranteeing OpenCV VideoCapture resource cleanup."""
        cls.validate_path(video_path)
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise VideoLoadError(f"Failed to open video stream: {os.path.basename(video_path)}")
            yield cap
        finally:
            cap.release()
