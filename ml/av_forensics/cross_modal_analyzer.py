"""
TRUTHNET Phase 6 — Cross-Modal Evidence Analyzer
Combines speech activity, per-track mouth motion, global/local synchronization,
and optional Phase 5 audio model outputs into traceable evidence items.
"""

from typing import Dict, Any, List, Optional


class CrossModalAnalyzer:
    """Builds structured, traceable cross-modal forensic evidence items."""

    def build_evidence(
        self,
        speech_activity: Dict[str, Any],
        track_analyses: List[Dict[str, Any]],
        audio_model_summary: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        evidence: List[Dict[str, Any]] = []
        ev_idx = 1

        # 1. Audio Speech Activity evidence
        sp_status = speech_activity.get("status", "unavailable")
        evidence.append({
            "evidence_id": f"av_ev_{ev_idx:04d}",
            "time_interval": "full_audio_stream",
            "source": "audio_speech_activity",
            "measurement": {
                "speech_interval_count": len(speech_activity.get("speech_intervals", [])),
                "active_ratio": speech_activity.get("active_ratio")
            },
            "method": speech_activity.get("method"),
            "availability_status": sp_status,
            "reliability": "heuristic_energy_estimation",
            "limitations": [
                "Energy-based estimation cannot distinguish speech from music or background noise."
            ]
        })
        ev_idx += 1

        # 2. Per-track Mouth Motion & Sync evidence
        for tr in track_analyses:
            tid = tr["track_id"]
            mm = tr.get("mouth_motion", {})
            ga = tr.get("global_alignment", {})
            la = tr.get("local_alignment", {})

            evidence.append({
                "evidence_id": f"av_ev_{ev_idx:04d}",
                "time_interval": f"{tr.get('first_timestamp', 0.0)}s-{tr.get('last_timestamp', 0.0)}s",
                "source": f"mouth_motion:{tid}",
                "measurement": {
                    "valid_landmark_frames": len(mm.get("timestamps", [])),
                    "detection_gaps": mm.get("detection_gaps")
                },
                "method": "normalized_lip_aperture_kinematics",
                "availability_status": mm.get("status", "unavailable"),
                "reliability": "dependent_on_landmark_backend",
                "limitations": [
                    "Mouth opening is a visual kinematic signal, not proof of spoken phonemes."
                ]
            })
            ev_idx += 1

            evidence.append({
                "evidence_id": f"av_ev_{ev_idx:04d}",
                "time_interval": f"{tr.get('first_timestamp', 0.0)}s-{tr.get('last_timestamp', 0.0)}s",
                "source": f"global_av_sync:{tid}",
                "measurement": {
                    "offset_seconds": ga.get("offset_seconds"),
                    "peak_correlation": ga.get("peak_correlation"),
                    "local_offset_shifts": len(la.get("offset_shift_events", []))
                },
                "method": ga.get("algorithm", "normalized_cross_correlation"),
                "availability_status": ga.get("status", "unavailable"),
                "reliability": ga.get("reliability", "unavailable"),
                "limitations": [
                    "Legitimate dubbing, voice-over, off-screen speech, or capture latency can cause offsets."
                ]
            })
            ev_idx += 1

        # 3. Optional Phase 5B Audio Model evidence
        if audio_model_summary is not None:
            evidence.append({
                "evidence_id": f"av_ev_{ev_idx:04d}",
                "time_interval": "full_audio_stream",
                "source": "phase5_audio_classifier",
                "measurement": audio_model_summary,
                "method": "logmel_cnn_inference",
                "availability_status": "available" if audio_model_summary.get("model_predictions_available") else "audio_model_unavailable",
                "reliability": "uncalibrated" if audio_model_summary.get("model_predictions_available") else "unavailable",
                "limitations": [
                    "Untrained or missing checkpoints are never substituted with synthetic scores."
                ]
            })

        return evidence
