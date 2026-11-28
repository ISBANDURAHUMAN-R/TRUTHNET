"""
TRUTHNET Phase 5 — Audio Loader
Decodes WAV natively via Python wave module (preserving multi-channel arrays)
and uses soundfile if installed for FLAC/OGG/MP3. Fails explicitly on unsupported codecs.
"""

import os
import wave
from typing import Dict, Any, Tuple
import numpy as np

from ml.audio_forensics.audio_validator import AudioValidator, AudioValidationError


class AudioLoadError(Exception):
    """Raised when an audio file cannot be decoded or is truncated/corrupted."""
    pass


class AudioLoader:
    """Decodes supported audio files into float32 arrays of shape (samples, channels)."""

    @staticmethod
    def load(audio_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        try:
            AudioValidator.validate_path(audio_path)
        except AudioValidationError as e:
            raise AudioLoadError(str(e)) from e

        ext = os.path.splitext(audio_path)[1].lower()

        if ext == ".wav":
            try:
                with wave.open(audio_path, "rb") as wf:
                    channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    sample_rate = wf.getframerate()
                    n_frames = wf.getnframes()
                    raw_bytes = wf.readframes(n_frames)

                if n_frames == 0 or len(raw_bytes) == 0:
                    raise AudioLoadError("Audio file contains zero decoded frames.")

                expected_bytes = n_frames * channels * sampwidth
                if len(raw_bytes) < expected_bytes:
                    raise AudioLoadError("Truncated WAV audio data: byte count shorter than header frame count.")

                if sampwidth == 1:
                    arr = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                elif sampwidth == 2:
                    arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                elif sampwidth == 4:
                    arr = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
                else:
                    raise AudioLoadError(f"Unsupported WAV bit depth: {sampwidth * 8}-bit")

                arr = arr.reshape(-1, channels)
                info = {
                    "sample_rate": int(sample_rate),
                    "channels": int(channels),
                    "sample_count": int(arr.shape[0]),
                    "bit_depth": int(sampwidth * 8),
                    "codec": "pcm_wav",
                    "decoder": "python_wave"
                }
                return arr, info
            except wave.Error as e:
                raise AudioLoadError(f"Corrupted or invalid WAV file: {e}") from e

        # Optional soundfile fallback for FLAC/OGG/etc. if installed
        try:
            import soundfile as sf  # type: ignore
            arr, sr = sf.read(audio_path, dtype="float32", always_2d=True)
            if arr.size == 0:
                raise AudioLoadError("Decoded audio contains zero samples.")
            sf_info = sf.info(audio_path)
            info = {
                "sample_rate": int(sr),
                "channels": int(arr.shape[1]),
                "sample_count": int(arr.shape[0]),
                "bit_depth": None,
                "codec": sf_info.subtype or ext.lstrip("."),
                "decoder": "soundfile"
            }
            return arr, info
        except ImportError:
            raise AudioLoadError(
                f"Decoder for '{ext}' requires optional 'soundfile'/'ffmpeg' which is not installed; "
                "only PCM '.wav' is supported natively in this environment."
            )
        except Exception as e:
            raise AudioLoadError(f"Failed to decode '{ext}' audio: {e}") from e
