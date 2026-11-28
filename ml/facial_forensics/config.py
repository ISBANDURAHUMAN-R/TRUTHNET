"""
TRUTHNET Phase 3 — Facial Forensics Configuration
Centralized, configurable thresholds and parameters for Stage 2-5 modules.
Thresholds are engineering parameters, not universal scientific standards.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class FacialForensicsConfig:
    target_size: Tuple[int, int] = (224, 224)
    face_margin_ratio: float = 0.20

    # Face detection
    min_face_size: int = 32
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5

    # Alignment
    min_alignment_angle_deg: float = 1.0
    max_alignment_angle_deg: float = 45.0

    # Face quality thresholds (configurable heuristics)
    min_image_resolution: int = 64
    min_face_resolution: int = 48
    min_blur_laplacian_var: float = 25.0
    min_brightness: float = 30.0
    max_brightness: float = 230.0
    min_landmark_completeness: float = 0.5

    # Frequency analysis
    fft_high_freq_radius_ratio: float = 0.50

    # Grad-CAM
    gradcam_target_layer: str = "backbone.features[-1]"
    gradcam_overlay_alpha: float = 0.45
