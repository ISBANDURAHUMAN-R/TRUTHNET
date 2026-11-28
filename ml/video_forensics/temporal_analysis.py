"""
TRUTHNET Phase 4 — Temporal Analysis Engine
Combines prediction, geometry, visual, and continuity consistency analyses
with rolling statistical summaries.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from ml.video_forensics.config import VideoForensicsConfig
from ml.video_forensics.consistency_analyzer import ConsistencyAnalyzer


class TemporalAnalyzer:
    """Computes temporal trajectories and rolling statistics across sampled video frames."""

    def __init__(self, config: Optional[VideoForensicsConfig] = None):
        self.config = config or VideoForensicsConfig()
        self.consistency = ConsistencyAnalyzer()

    def analyze(
        self,
        frame_records: List[Dict[str, Any]],
        face_tracks: List[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        img_w = metadata.get("width") or 224
        img_h = metadata.get("height") or 224

        pred_consistency = self.consistency.analyze_prediction_consistency(frame_records)
        geom_consistency = self.consistency.analyze_geometry_consistency(face_tracks, img_w, img_h)
        continuity = self.consistency.analyze_detection_continuity(frame_records)

        # Rolling statistics on usable FAKE probabilities
        usable = [
            r for r in frame_records
            if r.get("inference_status") == "success" and r["probabilities"].get("fake") is not None
        ]
        rolling_stats = []
        if usable:
            probs = [float(r["probabilities"]["fake"]) for r in usable]
            win = max(2, self.config.rolling_window_size)
            for idx, r in enumerate(usable):
                lo = max(0, idx - win + 1)
                window_vals = probs[lo:idx + 1]
                med = float(np.median(window_vals))
                mad = float(np.median(np.abs(np.array(window_vals) - med))) + 1e-6
                robust_z = (probs[idx] - med) / (1.4826 * mad)
                rolling_stats.append({
                    "frame_id": r["frame_id"],
                    "timestamp_seconds": r["timestamp_seconds"],
                    "fake_prob": round(probs[idx], 4),
                    "rolling_median": round(med, 4),
                    "robust_z_score": round(float(robust_z), 4)
                })

        return {
            "prediction_consistency": pred_consistency,
            "geometry_consistency": geom_consistency,
            "detection_continuity": continuity,
            "rolling_trajectory": rolling_stats,
            "note": (
                "Temporal indicators are descriptive statistical measurements over frame-level "
                "outputs; EfficientNet-B0 is an image classifier, not a trained temporal video model."
            )
        }
