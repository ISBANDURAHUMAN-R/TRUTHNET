"""
TRUTHNET Phase 6 — Audio-Video Forensics Configuration
All temporal resolution, offset search, and heuristic thresholds are explicitly documented.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class AVForensicsConfig:
    # Video sampling
    sampling_interval_seconds: float = 0.2  # 5 Hz default for temporal sync resolution
    max_frames: int = 120
    video_start_offset_seconds: float = 0.0

    # Audio & speech activity
    target_sample_rate: int = 16000
    audio_segment_duration_seconds: float = 2.0
    audio_start_offset_seconds: float = 0.0
    speech_frame_ms: float = 40.0
    speech_hop_ms: float = 20.0
    speech_energy_threshold: float = 0.015  # Heuristic RMS energy threshold

    # Temporal alignment & synchronization
    temporal_resolution_hz: float = 25.0  # 40ms common grid
    max_offset_seconds: float = 1.0
    window_duration_seconds: float = 2.0
    window_step_seconds: float = 1.0
    min_overlap_seconds: float = 0.8
    min_signal_std: float = 1e-4

    # Heuristic sync anomaly thresholds (not empirically validated)
    significant_offset_threshold_seconds: float = 0.25
    local_offset_jump_threshold_seconds: float = 0.30
    min_reliable_correlation: float = 0.25

    # Execution & optional components
    device: str = "cpu"
    landmark_backend: str = "auto"  # "auto", "mediapipe", "none"
    face_track_id: Optional[str] = None
    generate_visualizations: bool = True
