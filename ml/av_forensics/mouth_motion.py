"""
TRUTHNET Phase 6 — Mouth Motion Analysis
Computes inner/outer lip distances, mouth aperture, mouth width, normalized
opening ratio, velocity, and acceleration per face track from actual landmarks.
Never merges different face tracks and never classifies mouth opening as speech.
"""

from typing import Dict, Any, List, Optional
import numpy as np


class MouthMotionAnalyzer:
    """Computes normalized mouth motion trajectories from detected mouth landmarks."""

    @staticmethod
    def _euclidean(p1: Dict[str, float], p2: Dict[str, float]) -> float:
        return float(np.sqrt((p1["x"] - p2["x"]) ** 2 + (p1["y"] - p2["y"]) ** 2))

    def analyze_track(
        self,
        track_id: str,
        landmark_records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Analyzes a single face track's mouth landmark sequence.
        Expected landmark keys when available:
          upper_inner_lip, lower_inner_lip, upper_outer_lip, lower_outer_lip,
          left_mouth_corner, right_mouth_corner, and optional norm_scale_px.
        """
        usable = [
            r for r in landmark_records
            if r.get("status") == "success" and r.get("landmarks") is not None
        ]

        if not usable:
            return {
                "track_id": track_id,
                "status": "unavailable",
                "reason": "No valid localized mouth landmarks available for this track.",
                "timestamps": [],
                "normalized_opening_ratio": [],
                "inner_lip_distance_px": [],
                "outer_lip_distance_px": [],
                "mouth_width_px": [],
                "velocity": [],
                "acceleration": [],
                "detection_gaps": len(landmark_records)
            }

        timestamps: List[float] = []
        inner_dists: List[float] = []
        outer_dists: List[float] = []
        widths: List[float] = []
        norm_ratios: List[float] = []

        for r in usable:
            lm = r["landmarks"]
            required = ("upper_inner_lip", "lower_inner_lip", "left_mouth_corner", "right_mouth_corner")
            if not all(k in lm for k in required):
                continue

            inner_d = self._euclidean(lm["upper_inner_lip"], lm["lower_inner_lip"])
            width = self._euclidean(lm["left_mouth_corner"], lm["right_mouth_corner"])
            outer_d = (
                self._euclidean(lm["upper_outer_lip"], lm["lower_outer_lip"])
                if ("upper_outer_lip" in lm and "lower_outer_lip" in lm)
                else inner_d
            )

            scale = float(lm.get("norm_scale_px") or max(width, 1.0))
            if scale <= 1e-6:
                continue

            timestamps.append(round(float(r["timestamp_seconds"]), 4))
            inner_dists.append(round(inner_d, 4))
            outer_dists.append(round(outer_d, 4))
            widths.append(round(width, 4))
            norm_ratios.append(round(inner_d / scale, 6))

        if len(timestamps) < 2:
            return {
                "track_id": track_id,
                "status": "insufficient_data",
                "reason": "Fewer than 2 valid mouth landmark frames for motion computation.",
                "timestamps": timestamps,
                "normalized_opening_ratio": norm_ratios,
                "inner_lip_distance_px": inner_dists,
                "outer_lip_distance_px": outer_dists,
                "mouth_width_px": widths,
                "velocity": [],
                "acceleration": [],
                "detection_gaps": len(landmark_records) - len(timestamps)
            }

        t_arr = np.array(timestamps, dtype=float)
        r_arr = np.array(norm_ratios, dtype=float)
        dt = np.maximum(np.diff(t_arr), 1e-4)
        vel = np.diff(r_arr) / dt
        acc = np.diff(vel) / dt[1:] if len(vel) >= 2 else np.array([])

        return {
            "track_id": track_id,
            "status": "success",
            "timestamps": timestamps,
            "normalized_opening_ratio": norm_ratios,
            "inner_lip_distance_px": inner_dists,
            "outer_lip_distance_px": outer_dists,
            "mouth_width_px": widths,
            "velocity": [round(float(v), 6) for v in vel],
            "acceleration": [round(float(a), 6) for a in acc],
            "detection_gaps": len(landmark_records) - len(timestamps),
            "note": "Mouth aperture and velocity are visual kinematics, not proof of spoken phonemes."
        }
