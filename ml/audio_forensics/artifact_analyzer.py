"""
TRUTHNET Phase 5 — Acoustic Artifact Analyzer
Combines spectral and temporal observations with explicit scientific caveats.
"""

from typing import Dict, Any, List, Optional
from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.spectral_analysis import SpectralAnalyzer
from ml.audio_forensics.temporal_analysis import AudioTemporalAnalyzer


class AudioArtifactAnalyzer:
    """Aggregates exploratory spectral and temporal acoustic artifact observations."""

    def __init__(self, config: Optional[AudioForensicsConfig] = None):
        self.config = config or AudioForensicsConfig()
        self.spectral_analyzer = SpectralAnalyzer(config=self.config)
        self.temporal_analyzer = AudioTemporalAnalyzer(config=self.config)

    def analyze(self, segment_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        spectral_obs: List[Dict[str, Any]] = []
        for seg in segment_records:
            if seg.get("features_summary") is not None:
                spectral_obs.extend(
                    self.spectral_analyzer.analyze_segment(seg["segment_id"], seg["features_summary"])
                )

        temporal_res = self.temporal_analyzer.analyze(segment_records)
        all_artifacts = spectral_obs + temporal_res.get("abrupt_shift_events", [])

        return {
            "spectral_observations": spectral_obs,
            "temporal_analysis": temporal_res,
            "artifacts": all_artifacts,
            "limitations": [
                "Spectral and temporal acoustic observations are exploratory indicators, not proof of synthetic speech.",
                "Microphones, compression codecs (MP3/AAC), telephony channels, and room acoustics produce similar signatures."
            ]
        }
