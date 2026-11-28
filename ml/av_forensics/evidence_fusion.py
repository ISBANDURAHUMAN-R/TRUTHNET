"""
TRUTHNET Phase 6 — Multimodal Evidence Fusion Engine
Transparent rule-based aggregation preserving individual modality provenance,
missing modalities, and explicit uncertainty. Never emits a calibrated authenticity
probability or definitive forgery verdict.
"""

from typing import Dict, Any, List, Optional
from ml.av_forensics.config import AVForensicsConfig


OUTCOME_CATEGORIES = (
    "no_significant_anomaly_observed",
    "potential_sync_anomaly",
    "insufficient_evidence",
    "analysis_unavailable"
)


class EvidenceFusionEngine:
    """Aggregates cross-modal AV evidence into transparent outcome categories."""

    def __init__(self, config: Optional[AVForensicsConfig] = None):
        self.config = config or AVForensicsConfig()

    def fuse(
        self,
        audio_status: str,
        landmark_status: str,
        track_analyses: List[Dict[str, Any]],
        audio_model_available: bool,
        audio_model_summary: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        missing_modalities: List[str] = []
        if audio_status != "available":
            missing_modalities.append("audio_stream")
        if landmark_status == "mouth_landmarks_unavailable":
            missing_modalities.append("mouth_landmarks")
        if not audio_model_available:
            missing_modalities.append("trained_audio_classifier")

        # Determine if any track produced a reliable global or local synchronization measurement
        reliable_sync_tracks = []
        anomaly_signals: List[Dict[str, Any]] = []

        for tr in track_analyses:
            ga = tr.get("global_alignment", {})
            la = tr.get("local_alignment", {})
            if ga.get("status") == "success" and ga.get("reliability") == "moderate_or_high":
                reliable_sync_tracks.append(tr["track_id"])
                offset = ga.get("offset_seconds")
                if offset is not None and abs(offset) >= self.config.significant_offset_threshold_seconds:
                    anomaly_signals.append({
                        "track_id": tr["track_id"],
                        "type": "global_offset_exceeded",
                        "offset_seconds": offset,
                        "threshold_seconds": self.config.significant_offset_threshold_seconds,
                        "threshold_type": "heuristic"
                    })

            for shift in la.get("offset_shift_events", []):
                anomaly_signals.append({
                    "track_id": tr["track_id"],
                    "type": "local_offset_shift",
                    **shift
                })

        if audio_status != "available" or landmark_status == "mouth_landmarks_unavailable":
            if not reliable_sync_tracks:
                outcome = "analysis_unavailable" if (audio_status != "available" and landmark_status == "mouth_landmarks_unavailable") else "insufficient_evidence"
            else:
                outcome = "potential_sync_anomaly" if anomaly_signals else "no_significant_anomaly_observed"
        elif not reliable_sync_tracks:
            outcome = "insufficient_evidence"
        elif anomaly_signals:
            outcome = "potential_sync_anomaly"
        else:
            outcome = "no_significant_anomaly_observed"

        return {
            "outcome_category": outcome,
            "fusion_method": "transparent_rule_based_aggregation",
            "missing_modalities": missing_modalities,
            "audio_model_status": "available" if audio_model_available else "audio_model_unavailable",
            "reliable_sync_tracks": reliable_sync_tracks,
            "sync_anomaly_signals": anomaly_signals,
            "audio_model_summary": audio_model_summary,
            "uncertainty_note": (
                "Outcome category reflects observed cross-modal synchronization signals under "
                "heuristic thresholds; it is NOT proof of deepfake manipulation or authenticity."
            )
        }
