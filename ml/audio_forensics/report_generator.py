"""
TRUTHNET Phase 5 — Audio Forensic Report Generator
Builds versioned JSON reports with NaN/Inf sanitization and non-circular report_sha256.
"""

import os
import json
import math
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List


def sanitize_audio_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_audio_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_audio_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_audio_json(obj.item())
    return obj


class AudioReportGenerator:
    """Constructs and exports TRUTHNET Phase 5 structured JSON forensic reports."""

    SCHEMA_VERSION = "1.0"

    @classmethod
    def build_report(
        cls,
        audio_metadata: Dict[str, Any],
        preprocessing_info: Dict[str, Any],
        quality_overall: Dict[str, Any],
        models_info: List[Dict[str, Any]],
        segments: List[Dict[str, Any]],
        acoustic_features_overall: Dict[str, Any],
        artifact_results: Dict[str, Any],
        evidence_summary: Dict[str, Any],
        visualizations: List[Dict[str, str]],
        warnings: List[str],
        config_dict: Dict[str, Any],
        analysis_status: str = "completed"
    ) -> Dict[str, Any]:
        payload = sanitize_audio_json({
            "schema_version": cls.SCHEMA_VERSION,
            "analysis_type": "audio_forensics",
            "project": "TRUTHNET",
            "phase": 5,
            "analysis_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "audio": {
                "filename": audio_metadata.get("filename"),
                "sha256": audio_metadata.get("sha256"),
                "file_size_bytes": audio_metadata.get("file_size_bytes"),
                "duration_seconds": audio_metadata.get("duration_seconds"),
                "sample_rate": audio_metadata.get("sample_rate"),
                "channels": audio_metadata.get("channels"),
                "sample_count": audio_metadata.get("sample_count"),
                "bit_depth": audio_metadata.get("bit_depth"),
                "codec": audio_metadata.get("codec")
            },
            "analysis": {
                "status": analysis_status,
                "segment_count": evidence_summary.get("total_segments", 0),
                "analyzed_segment_count": evidence_summary.get("analyzed_segments", 0),
                "skipped_segment_count": evidence_summary.get("skipped_segments", 0),
                "failed_segment_count": evidence_summary.get("failed_segments", 0)
            },
            "configuration": config_dict,
            "preprocessing": preprocessing_info,
            "quality_assessment": quality_overall,
            "models": models_info,
            "segments": segments,
            "acoustic_features": acoustic_features_overall,
            "spectral_analysis": {
                "observations": artifact_results.get("spectral_observations", []),
                "temporal_analysis": artifact_results.get("temporal_analysis", {})
            },
            "artifacts": artifact_results.get("artifacts", []),
            "evidence_summary": evidence_summary,
            "visualizations": visualizations,
            "warnings": warnings,
            "limitations": [
                "Acoustic and spectral observations are exploratory indicators, not proof of synthetic speech.",
                "Microphones, audio compression (MP3/AAC), telephony, and room acoustics can mimic spectral artifacts.",
                "Trained audio deepfake classification requires a validated checkpoint trained on real datasets (e.g. ASVspoof)."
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
