"""
TRUTHNET Phase 5 — Audio Temporal Analyzer
Measures segment-to-segment transitions in RMS amplitude, spectral centroid, and flux.
"""

from typing import Dict, Any, List, Optional
import numpy as np
from ml.audio_forensics.config import AudioForensicsConfig


class AudioTemporalAnalyzer:
    """Tracks acoustic stability across consecutive audio segments."""

    def __init__(self, config: Optional[AudioForensicsConfig] = None):
        self.config = config or AudioForensicsConfig()

    def analyze(self, segment_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid = [s for s in segment_records if s.get("features_summary") is not None]
        if len(valid) < 2:
            return {
                "status": "insufficient_segments",
                "usable_segment_count": len(valid),
                "transitions": [],
                "abrupt_shift_events": []
            }

        transitions = []
        abrupt_events = []

        for i in range(1, len(valid)):
            prev_s = valid[i - 1]
            curr_s = valid[i]
            pf = prev_s["features_summary"]
            cf = curr_s["features_summary"]

            rms_delta = abs(cf["time_domain"]["rms"] - pf["time_domain"]["rms"])
            centroid_delta = abs(
                cf["frequency_domain"]["spectral_centroid_hz"] - pf["frequency_domain"]["spectral_centroid_hz"]
            )
            rel_centroid_jump = centroid_delta / max(pf["frequency_domain"]["spectral_centroid_hz"], 100.0)

            transitions.append({
                "from_segment_id": prev_s["segment_id"],
                "to_segment_id": curr_s["segment_id"],
                "timestamp_seconds": curr_s["start_seconds"],
                "abs_rms_delta": round(rms_delta, 6),
                "abs_centroid_delta_hz": round(centroid_delta, 2),
                "relative_centroid_jump": round(rel_centroid_jump, 4)
            })

            if rel_centroid_jump >= self.config.segment_flux_jump_threshold:
                abrupt_events.append({
                    "segment_id": curr_s["segment_id"],
                    "timestamp_seconds": curr_s["start_seconds"],
                    "feature_name": "relative_spectral_centroid_jump",
                    "measured_value": round(rel_centroid_jump, 4),
                    "threshold": self.config.segment_flux_jump_threshold,
                    "threshold_type": "heuristic",
                    "analysis_method": "adjacent_segment_centroid_delta",
                    "limitations": "Natural speaker pauses, breathing, or background noise changes cause spectral shifts."
                })

        return {
            "status": "success",
            "usable_segment_count": len(valid),
            "mean_abs_rms_delta": round(float(np.mean([t["abs_rms_delta"] for t in transitions])), 6),
            "max_abs_centroid_delta_hz": round(float(np.max([t["abs_centroid_delta_hz"] for t in transitions])), 2),
            "transitions": transitions,
            "abrupt_shift_events": abrupt_events
        }
