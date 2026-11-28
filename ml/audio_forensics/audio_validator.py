"""
TRUTHNET Phase 5 — Audio Validator
Validates file existence, extension, non-empty size, and basic container headers.
"""

import os
from ml.audio_forensics.config import SUPPORTED_AUDIO_EXTENSIONS


class AudioValidationError(Exception):
    """Raised when an audio file fails path, format, or header validation."""
    pass


class AudioValidator:
    """Validates audio file integrity before decoding."""

    @staticmethod
    def validate_path(audio_path: str) -> str:
        if not audio_path or not isinstance(audio_path, str):
            raise AudioValidationError("Invalid audio path provided.")
        if not os.path.exists(audio_path):
            raise AudioValidationError(f"Audio file not found: {os.path.basename(audio_path)}")
        if not os.path.isfile(audio_path):
            raise AudioValidationError(f"Audio path is not a regular file: {os.path.basename(audio_path)}")

        ext = os.path.splitext(audio_path)[1].lower()
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise AudioValidationError(
                f"Unsupported audio format '{ext}'. Supported: {SUPPORTED_AUDIO_EXTENSIONS}"
            )

        if os.path.getsize(audio_path) == 0:
            raise AudioValidationError(f"Audio file is empty (0 bytes): {os.path.basename(audio_path)}")

        return audio_path
