"""
TRUTHNET Phase 5 — Audio Forensics Configuration
All thresholds and DSP parameters are explicitly documented and configurable.
"""

from dataclasses import dataclass
from typing import Tuple, Optional


SUPPORTED_AUDIO_EXTENSIONS: Tuple[str, ...] = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg")


@dataclass
class AudioForensicsConfig:
    # Decoding & preprocessing
    target_sample_rate: int = 16000
    convert_to_mono: bool = True
    remove_dc_offset: bool = False  # Preserve raw signal unless explicitly enabled
    dc_offset_warning_threshold: float = 0.05

    # Segmentation
    segmentation_mode: str = "fixed"  # "fixed", "overlap", "energy_vad", "time_range"
    segment_duration_seconds: float = 3.0
    segment_overlap_seconds: float = 0.5
    start_time_seconds: float = 0.0
    end_time_seconds: Optional[float] = None
    max_segments: int = 120
    min_segment_seconds: float = 0.25

    # Quality thresholds (heuristic engineering parameters)
    min_rms_amplitude: float = 1e-4
    silence_threshold: float = 0.01
    max_silence_ratio: float = 0.90
    clipping_threshold: float = 0.99
    max_clipping_ratio: float = 0.02

    # Acoustic feature extraction
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    n_mfcc: int = 13

    # Heuristic spectral/temporal artifact thresholds (not empirically validated)
    high_freq_cutoff_ratio: float = 0.75  # Relative to Nyquist
    spectral_rolloff_percent: float = 0.85
    low_hf_energy_ratio_threshold: float = 0.01  # Potential bandwidth limitation / vocoder smoothing
    segment_flux_jump_threshold: float = 0.35

    # Inference & visualization
    batch_size: int = 8
    device: str = "cpu"
    generate_visualizations: bool = True
