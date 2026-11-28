"""
TRUTHNET Phase 6 — Cross-Modal Forensic Report Generator
Produces versioned JSON reports with NaN/Inf sanitization and non-circular SHA-256.
"""

import os
import json
import math
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List


def sanitize_av_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_av_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_av_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_av_json(obj.item())
    return obj


class AVReportGenerator:
    """Builds and exports TRUTHNET Phase 6 JSON reports."""

    SCHEMA_VERSION = "1.0"

    @classmethod
    def build_report(
        cls,
        video_metadata: Dict[str, Any],
        audio_metadata: Dict[str, Any],
        config_dict: Dict[str, Any],
        landmark_backend: str,
        model_metadata: Dict[str, Any],
        timeline_info: Dict[str, Any],
        speech_activity: Dict[str, Any],
        track_analyses: List[Dict[str, Any]],
        cross_modal_evidence: List[Dict[str, Any]],
        fusion_result: Dict[str, Any],
        visualizations: List[Dict[str, str]],
        warnings: List[str],
        processing_duration_seconds: float,
        analysis_status: str
    ) -> Dict[str, Any]:
        payload = sanitize_av_json({
            "report_id": str(uuid.uuid4()),
            "schema_version": cls.SCHEMA_VERSION,
            "analysis_type": "audio_video_synchronization",
            "project": "TRUTHNET",
            "phase": 6,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "analysis_status": analysis_status,
            "processing_duration_seconds": round(processing_duration_seconds, 3),
            "source_media_hash": {
                "video_sha256": video_metadata.get("sha256"),
                "audio_sha256": (audio_metadata or {}).get("sha256")
            },
            "video_stream_metadata": video_metadata,
            "audio_stream_metadata": audio_metadata,
            "processing_configuration": config_dict,
            "landmark_backend": landmark_backend,
            "model_metadata": model_metadata,
            "timeline": timeline_info,
            "speech_activity": {
                k: v for k, v in speech_activity.items()
                if k not in ("timestamps", "activity_values")  # Keep concise summary in main report
            },
            "track_synchronization": track_analyses,
            "cross_modal_evidence": cross_modal_evidence,
            "evidence_fusion": fusion_result,
            "missing_modalities": fusion_result.get("missing_modalities", []),
            "visualizations": visualizations,
            "warnings": warnings,
            "limitations": [
                "Audio-video offset or low correlation is NOT definitive proof of deepfake manipulation.",
                "Legitimate dubbing, voice-over, editing cuts, off-screen speech, music, and capture latency cause offsets.",
                "Energy-based speech activity is an estimation, not a validated ASR or phoneme recognizer.",
                "Mouth aperture kinematics do not verify spoken phonemes or speaker identity."
            ]
        })

        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        report_hash = hashlib.sha256(canonical).hexdigest()
        payload["integrity"] = {
            "hash_algorithm": "sha256",
            "hashed_scope": "canonical_json_excluding_integrity_block",
            "report_sha256": report_hash
        }
        return payload

    @staticmethod
    def save_json(report: Dict[str, Any], output_path: str, pretty: bool = True) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2 if pretty else None, allow_nan=False)
        return output_path
