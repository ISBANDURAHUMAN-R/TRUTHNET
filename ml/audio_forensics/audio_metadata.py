"""
TRUTHNET Phase 5 — Audio Metadata Extractor
Extracts file size, SHA-256 (reusing Phase 1 AudioPreprocessor), sample rate,
channels, sample count, duration, bit depth, and codec.
"""

import os
from typing import Dict, Any

from ml.preprocessing.audio_preprocessor import AudioPreprocessor as Phase1AudioPreprocessor


class AudioMetadataExtractor:
    """Extracts traceable metadata from decoded audio and file headers."""

    @staticmethod
    def extract(audio_path: str, decode_info: Dict[str, Any]) -> Dict[str, Any]:
        sr = int(decode_info["sample_rate"])
        n_samples = int(decode_info["sample_count"])
        duration = round(n_samples / float(sr), 4) if sr > 0 else None

        return {
            "filename": os.path.basename(audio_path),
            "sha256": Phase1AudioPreprocessor.compute_sha256(audio_path),
            "file_size_bytes": os.path.getsize(audio_path),
            "sample_rate": sr,
            "channels": int(decode_info["channels"]),
            "sample_count": n_samples,
            "duration_seconds": duration,
            "bit_depth": decode_info.get("bit_depth"),
            "codec": decode_info.get("codec"),
            "decoder": decode_info.get("decoder")
        }
