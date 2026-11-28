"""
TRUTHNET Phase 4 — Video-Level Evidence Aggregator
Computes descriptive statistics across frame-level predictions and face tracks.
Explicitly avoids converting frame-level averages into an authenticity verdict.
"""

from typing import Dict, Any, List
import numpy as np


class VideoEvidenceAggregator:
    """Aggregates frame-level predictions, skipped/failed counts, and temporal evidence."""

    def aggregate(
        self,
        metadata: Dict[str, Any],
        frame_records: List[Dict[str, Any]],
        face_tracks: List[Dict[str, Any]],
        temporal_analysis: Dict[str, Any],
        anomalies: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        sampled_count = len(frame_records)
        decoded_count = sum(1 for r in frame_records if r.get("decode_ok", False))
        analyzed_frames = [
            r for r in frame_records
            if r.get("inference_status") == "success" and r["probabilities"].get("fake") is not None
        ]
        skipped_count = sum(
            1 for r in frame_records
            if r.get("inference_status") in ("skipped", "skipped_duplicate")
        )
        failed_count = sum(1 for r in frame_records if r.get("inference_status") == "failed")

        usable_n = len(analyzed_frames)
        if usable_n > 0:
            real_probs = [float(r["probabilities"]["real"]) for r in analyzed_frames]
            fake_probs = [float(r["probabilities"]["fake"]) for r in analyzed_frames]
            stats = {
                "usable_predictions_count": usable_n,
                "mean_real_probability": round(float(np.mean(real_probs)), 4),
                "mean_fake_probability": round(float(np.mean(fake_probs)), 4),
                "median_fake_probability": round(float(np.median(fake_probs)), 4),
                "min_fake_probability": round(float(np.min(fake_probs)), 4),
                "max_fake_probability": round(float(np.max(fake_probs)), 4),
                "std_fake_probability": round(float(np.std(fake_probs)), 4),
                "fake_predicted_frames": sum(1 for r in analyzed_frames if r.get("predicted_class_id") == 1),
                "real_predicted_frames": sum(1 for r in analyzed_frames if r.get("predicted_class_id") == 0)
            }
        else:
            stats = {
                "usable_predictions_count": 0,
                "mean_real_probability": None,
                "mean_fake_probability": None,
                "median_fake_probability": None,
                "min_fake_probability": None,
                "max_fake_probability": None,
                "std_fake_probability": None,
                "fake_predicted_frames": 0,
                "real_predicted_frames": 0
            }

        return {
            "video_duration_seconds": metadata.get("duration_seconds"),
            "total_video_frames": metadata.get("frame_count"),
            "sampled_frames_count": sampled_count,
            "decoded_frames_count": decoded_count,
            "analyzed_frames_count": usable_n,
            "skipped_frames_count": skipped_count,
            "failed_frames_count": failed_count,
            "face_tracks_count": len(face_tracks),
            "prediction_transition_count": temporal_analysis.get("prediction_consistency", {}).get("transition_count", 0),
            "temporal_anomalies_count": len(anomalies),
            "descriptive_statistics": stats,
            "interpretation_note": (
                "Descriptive statistics summarize frame-level outputs of an image classifier (EfficientNet-B0). "
                "Mean frame probability is NOT a calibrated video-level probability or proof of authenticity/forgery."
            )
        }
