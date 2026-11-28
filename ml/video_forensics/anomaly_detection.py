"""
TRUTHNET Phase 4 — Temporal Anomaly Detector
Transparent, interpretable heuristic anomaly detection over temporal trajectories.
All thresholds are explicitly marked as heuristic, never empirically validated.
"""

from typing import Dict, Any, List, Optional

from ml.video_forensics.config import VideoForensicsConfig


class TemporalAnomalyDetector:
    """Flags abrupt prediction jumps, robust-Z spikes, and face-track discontinuities."""

    def __init__(self, config: Optional[VideoForensicsConfig] = None):
        self.config = config or VideoForensicsConfig()

    def detect(
        self,
        temporal_results: Dict[str, Any],
        face_tracks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        anomalies: List[Dict[str, Any]] = []

        # 1. Abrupt frame-to-frame probability jumps
        deltas = temporal_results.get("prediction_consistency", {}).get("prob_deltas", [])
        for d in deltas:
            val = d["abs_fake_prob_delta"]
            if val >= self.config.anomaly_prob_jump_threshold:
                severity = "high" if val >= 0.60 else "medium"
                anomalies.append({
                    "start_timestamp": d["from_timestamp"],
                    "end_timestamp": d["to_timestamp"],
                    "frame_ids": [d["from_frame_id"], d["to_frame_id"]],
                    "track_ids": [],
                    "feature": "abs_fake_prob_delta",
                    "observed_value": val,
                    "baseline_value": 0.0,
                    "threshold": self.config.anomaly_prob_jump_threshold,
                    "threshold_type": "heuristic",
                    "detection_method": "consecutive_frame_probability_delta",
                    "severity": severity,
                    "explanation": f"FAKE probability shifted by {val:.4f} between consecutive sampled frames.",
                    "limitations": "Camera motion, lighting shifts, or partial occlusion can cause frame-level prediction jumps."
                })

        # 2. Rolling robust median-based Z-score spikes
        for pt in temporal_results.get("rolling_trajectory", []):
            z = abs(pt["robust_z_score"])
            if z >= self.config.anomaly_rolling_z_threshold:
                anomalies.append({
                    "start_timestamp": pt["timestamp_seconds"],
                    "end_timestamp": pt["timestamp_seconds"],
                    "frame_ids": [pt["frame_id"]],
                    "track_ids": [],
                    "feature": "rolling_robust_z_score",
                    "observed_value": round(pt["robust_z_score"], 4),
                    "baseline_value": pt["rolling_median"],
                    "threshold": self.config.anomaly_rolling_z_threshold,
                    "threshold_type": "heuristic",
                    "detection_method": "rolling_mad_z_score",
                    "severity": "medium",
                    "explanation": f"Frame FAKE probability ({pt['fake_prob']:.4f}) deviated from rolling median ({pt['rolling_median']:.4f}).",
                    "limitations": "Short rolling windows can produce elevated Z-scores on low-variance sequences."
                })

        # 3. Abrupt bounding-box displacement jumps within a face track
        for tr in face_tracks:
            obs = tr.get("observations", [])
            for i in range(1, len(obs)):
                dist = obs[i].get("center_dist_norm")
                if dist is not None and dist >= self.config.anomaly_bbox_jump_norm_threshold:
                    anomalies.append({
                        "start_timestamp": obs[i - 1]["timestamp_seconds"],
                        "end_timestamp": obs[i]["timestamp_seconds"],
                        "frame_ids": [obs[i - 1]["frame_id"], obs[i]["frame_id"]],
                        "track_ids": [tr["track_id"]],
                        "feature": "normalized_bbox_displacement",
                        "observed_value": dist,
                        "baseline_value": 0.0,
                        "threshold": self.config.anomaly_bbox_jump_norm_threshold,
                        "threshold_type": "heuristic",
                        "detection_method": "track_displacement_threshold",
                        "severity": "low",
                        "explanation": f"Face bounding box displaced by {dist:.4f} normalized diagonal units.",
                        "limitations": "Rapid head movement, camera pans, or scene cuts naturally cause large displacements."
                    })

        return anomalies
