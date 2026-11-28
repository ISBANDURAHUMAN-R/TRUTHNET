"""
TRUTHNET Phase 4 — Video Forensics Configuration
All heuristic thresholds are explicitly documented and configurable.
"""

from dataclasses import dataclass, field
from typing import Tuple, List


SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")


@dataclass
class VideoForensicsConfig:
    # Sampling
    sampling_method: str = "uniform"  # "uniform", "fixed_count", "time_range"
    sampling_interval_seconds: float = 1.0
    fixed_frame_count: int = 16
    max_frames: int = 120
    start_time_seconds: float = 0.0
    end_time_seconds: float | None = None

    # Duplicate frame detection (heuristic: mean absolute pixel diff on 64x64 gray)
    duplicate_mad_threshold: float = 1.0

    # Frame quality thresholds (heuristic)
    min_frame_resolution: int = 64
    min_blur_laplacian_var: float = 20.0
    min_brightness: float = 25.0
    max_brightness: float = 235.0
    min_contrast_std: float = 10.0

    # Phase 2 & Phase 3 integration
    batch_size: int = 8
    face_analysis_interval: int = 3  # Run Phase 3 facial forensics every Nth usable frame
    enable_gradcam: bool = True
    device: str = "cpu"

    # Face tracking (IoU + normalized center distance heuristic)
    track_min_iou: float = 0.20
    track_max_center_dist_norm: float = 0.25
    track_max_missed_frames: int = 3

    # Temporal anomaly detection (heuristic thresholds, not empirically validated)
    anomaly_prob_jump_threshold: float = 0.35
    anomaly_rolling_z_threshold: float = 2.5
    anomaly_bbox_jump_norm_threshold: float = 0.20
    anomaly_visual_diff_threshold: float = 45.0
    rolling_window_size: int = 5

    # Visualization & output
    generate_visualizations: bool = True
    contact_sheet_max_frames: int = 16
    severity_levels: List[str] = field(default_factory=lambda: ["low", "medium", "high"])
