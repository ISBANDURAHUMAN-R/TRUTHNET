"""
TRUTHNET Phase 5 — Audio Visualization Engine
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np

from ml.audio_forensics.explainability import AudioExplainabilityEngine


class AudioForensicVisualizer:
    """Generates waveform, Log-Mel spectrogram, and MFCC PNG artifacts."""

    def generate_all(
        self,
        output_dir: str,
        prefix: str,
        signal_1d: np.ndarray,
        sample_rate: int,
        log_mel: Optional[np.ndarray] = None,
        mfcc: Optional[np.ndarray] = None
    ) -> List[Dict[str, str]]:
        os.makedirs(output_dir, exist_ok=True)
        artifacts: List[Dict[str, str]] = []

        p_wave = AudioExplainabilityEngine.render_waveform(
            signal_1d, sample_rate, os.path.join(output_dir, f"{prefix}_01_waveform.png")
        )
        artifacts.append({"type": "waveform", "path": p_wave})

        if log_mel is not None and log_mel.size > 0:
            p_mel = AudioExplainabilityEngine.render_matrix_heatmap(
                log_mel, "Log-Mel Spectrogram (80 Mel Bands, dB)",
                os.path.join(output_dir, f"{prefix}_02_log_mel_spectrogram.png")
            )
            artifacts.append({"type": "log_mel_spectrogram", "path": p_mel})

        if mfcc is not None and mfcc.size > 0:
            p_mfcc = AudioExplainabilityEngine.render_matrix_heatmap(
                mfcc, f"MFCC Features ({mfcc.shape[0]} Coefficients)",
                os.path.join(output_dir, f"{prefix}_03_mfcc_heatmap.png")
            )
            artifacts.append({"type": "mfcc_heatmap", "path": p_mfcc})

        return artifacts
