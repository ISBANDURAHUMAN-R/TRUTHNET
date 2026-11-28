"""
TRUTHNET Phase 5 — Audio Forensic Preprocessor
Maintains both original decoded signal metadata and analysis-preprocessed signal
(mono conversion, resampling, optional DC removal) without destructive denoising.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from scipy import signal

from ml.audio_forensics.config import AudioForensicsConfig


class AudioForensicPreprocessor:
    """Prepares audio signals for acoustic analysis while preserving provenance."""

    def __init__(self, config: Optional[AudioForensicsConfig] = None):
        self.config = config or AudioForensicsConfig()

    def process(
        self,
        raw_audio_2d: np.ndarray,
        original_sr: int
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Converts (samples, channels) float32 array into a 1D finite float32 signal
        at config.target_sample_rate, recording every transformation applied.
        """
        if raw_audio_2d.size == 0:
            raise ValueError("Cannot preprocess empty audio signal.")
        if not np.all(np.isfinite(raw_audio_2d)):
            raise ValueError("Audio signal contains non-finite (NaN/Inf) samples.")

        orig_channels = raw_audio_2d.shape[1] if raw_audio_2d.ndim == 2 else 1
        transformations = []

        # 1. Channel conversion (average to mono if multi-channel)
        if raw_audio_2d.ndim == 2 and orig_channels > 1 and self.config.convert_to_mono:
            mono = np.mean(raw_audio_2d, axis=1).astype(np.float32)
            transformations.append(f"averaged_{orig_channels}ch_to_mono")
        elif raw_audio_2d.ndim == 2:
            mono = raw_audio_2d[:, 0].astype(np.float32)
        else:
            mono = raw_audio_2d.astype(np.float32)

        # 2. Measure DC offset
        dc_offset = float(np.mean(mono))
        if self.config.remove_dc_offset:
            mono = (mono - dc_offset).astype(np.float32)
            transformations.append("dc_offset_removed")

        # 3. Resample to target sample rate
        target_sr = self.config.target_sample_rate
        resampling_method = "none"
        if original_sr != target_sr and len(mono) > 0:
            target_len = max(1, int(round(len(mono) * float(target_sr) / float(original_sr))))
            mono = signal.resample(mono, target_len).astype(np.float32)
            resampling_method = "scipy_signal_resample_fft"
            transformations.append(f"resampled_{original_sr}Hz_to_{target_sr}Hz")

        prep_info = {
            "original_sample_rate": int(original_sr),
            "original_channels": int(orig_channels),
            "target_sample_rate": int(target_sr),
            "target_channels": 1,
            "resampling_method": resampling_method,
            "dc_offset_measured": round(dc_offset, 6),
            "dc_offset_removed": self.config.remove_dc_offset,
            "denoising_applied": False,
            "transformations": transformations
        }
        return mono, prep_info
