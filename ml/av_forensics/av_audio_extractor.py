"""
TRUTHNET Phase 6 — Audio Stream Extraction
Extracts embedded audio via FFmpeg when available, or loads an explicitly
provided separate audio file via Phase 5 AudioLoader. Never fabricates audio.
"""

import os
import shutil
import subprocess
import tempfile
from typing import Dict, Any, Optional, Tuple
import numpy as np

from ml.audio_forensics.audio_loader import AudioLoader, AudioLoadError
from ml.audio_forensics.audio_metadata import AudioMetadataExtractor
from ml.audio_forensics.audio_preprocessor import AudioForensicPreprocessor
from ml.audio_forensics.config import AudioForensicsConfig


class AVAudioExtractor:
    """Extracts embedded video audio or loads an explicit separate audio stream."""

    def __init__(self, target_sample_rate: int = 16000):
        self.target_sample_rate = target_sample_rate
        self.preprocessor = AudioForensicPreprocessor(
            AudioForensicsConfig(target_sample_rate=target_sample_rate)
        )

    def extract_or_load(
        self,
        video_path: str,
        separate_audio_path: Optional[str] = None
    ) -> Dict[str, Any]:
        # Case 1: Explicit separate audio input
        if separate_audio_path is not None:
            try:
                raw_2d, dec_info = AudioLoader.load(separate_audio_path)
                meta = AudioMetadataExtractor.extract(separate_audio_path, dec_info)
                sig_1d, prep_info = self.preprocessor.process(raw_2d, meta["sample_rate"])
                return {
                    "status": "available",
                    "audio_source": "separate_audio_file",
                    "is_embedded_stream": False,
                    "signal_1d": sig_1d,
                    "sample_rate": self.target_sample_rate,
                    "metadata": meta,
                    "preprocessing": prep_info,
                    "reason": None
                }
            except AudioLoadError as e:
                return {
                    "status": "unavailable",
                    "audio_source": "separate_audio_file",
                    "is_embedded_stream": False,
                    "signal_1d": None,
                    "sample_rate": None,
                    "metadata": None,
                    "preprocessing": None,
                    "reason": f"Failed to load separate audio file: {e}"
                }

        # Case 2: Embedded audio stream via FFmpeg
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return {
                "status": "unavailable",
                "audio_source": "embedded_video_stream",
                "is_embedded_stream": True,
                "signal_1d": None,
                "sample_rate": None,
                "metadata": None,
                "preprocessing": None,
                "reason": (
                    "FFmpeg is not installed on this host; cannot demux embedded audio stream "
                    "from video container. Supply --audio <wav_path> for explicit separate-stream analysis."
                )
            }

        with tempfile.TemporaryDirectory() as td:
            wav_out = os.path.join(td, "extracted.wav")
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", str(self.target_sample_rate), "-ac", "1", wav_out],
                capture_output=True, text=True, timeout=30
            )
            if proc.returncode != 0 or not os.path.exists(wav_out) or os.path.getsize(wav_out) == 0:
                return {
                    "status": "unavailable",
                    "audio_source": "embedded_video_stream",
                    "is_embedded_stream": True,
                    "signal_1d": None,
                    "sample_rate": None,
                    "metadata": None,
                    "preprocessing": None,
                    "reason": "No decodable embedded audio stream found in video."
                }
            raw_2d, dec_info = AudioLoader.load(wav_out)
            meta = AudioMetadataExtractor.extract(wav_out, dec_info)
            sig_1d, prep_info = self.preprocessor.process(raw_2d, meta["sample_rate"])
            return {
                "status": "available",
                "audio_source": "embedded_video_stream",
                "is_embedded_stream": True,
                "signal_1d": sig_1d,
                "sample_rate": self.target_sample_rate,
                "metadata": meta,
                "preprocessing": prep_info,
                "reason": None
            }
