"""
TRUTHNET Phase 3 — Unified Statistical Artifact Analyzer
Composes BoundaryAnalyzer, FrequencyAnalyzer, and TextureAnalyzer.
"""

from typing import Dict, Any, Optional
import numpy as np

from ml.facial_forensics.boundary_analysis import BoundaryAnalyzer
from ml.facial_forensics.frequency_analysis import FrequencyAnalyzer
from ml.facial_forensics.texture_analysis import TextureAnalyzer


class FacialArtifactAnalyzer:
    """Orchestrates exploratory boundary, frequency, and texture analyses."""

    def __init__(self, high_freq_radius_ratio: float = 0.50):
        self.boundary_analyzer = BoundaryAnalyzer()
        self.frequency_analyzer = FrequencyAnalyzer(high_freq_radius_ratio=high_freq_radius_ratio)
        self.texture_analyzer = TextureAnalyzer()

    def analyze(
        self,
        aligned_rgb: np.ndarray,
        regions: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        boundary = self.boundary_analyzer.analyze(aligned_rgb)
        frequency = self.frequency_analyzer.analyze(aligned_rgb)
        texture = self.texture_analyzer.analyze(aligned_rgb, regions or {})

        return {
            "status": "exploratory_indicator",
            "boundary_analysis": boundary,
            "frequency_analysis": frequency,
            "texture_analysis": texture,
            "limitations": [
                "All artifact measurements are exploratory statistical indicators, not proof of manipulation."
            ]
        }
