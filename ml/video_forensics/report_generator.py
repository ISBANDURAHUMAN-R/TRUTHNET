"""
TRUTHNET Phase 4 — Video Forensic Report Generator
Generates versioned JSON reports with NaN/Inf sanitization and deterministic
non-circular report_sha256 integrity hashing.
"""

import os
import json
import math
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List


def sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_json_value(obj.item())
    return obj


class VideoReportGenerator:
    """Builds and exports TRUTHNET Phase 4 structured JSON reports."""

    SCHEMA_VERSION = "1.0"

    @classmethod
    def build_report(
        cls,
        video_metadata: Dict[str, Any],
        sampling_info: Dict[str, Any],
        models_info: List[Dict[str, Any]],
        frames: List[Dict[str, Any]],
        face_tracks: List[Dict[str, Any]],
        temporal_analysis: Dict[str, Any],
        anomalies: List[Dict[str, Any]],
        evidence_summary: Dict[str, Any],
        visualizations: List[Dict[str, str]],
        warnings: List[str],
        config_dict: Dict[str, Any],
        analysis_status: str = "completed"
    ) -> Dict[str, Any]:
        payload = sanitize_json_value({
            "schema_version": cls.SCHEMA_VERSION,
            "analysis_type": "video_forensics",
            "project": "TRUTHNET",
            "phase": 4,
            "analysis_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "video": {
                "filename": video_metadata.get("filename"),
                "sha256": video_metadata.get("sha256"),
                "file_size_bytes": video_metadata.get("file_size_bytes"),
                "duration_seconds": video_metadata.get("duration_seconds"),
                "width": video_metadata.get("width"),
                "height": video_metadata.get("height"),
                "fps": video_metadata.get("fps"),
                "frame_count": video_metadata.get("frame_count"),
                "codec": video_metadata.get("codec"),
                "pixel_format": video_metadata.get("pixel_format"),
                "metadata_sources": video_metadata.get("metadata_sources", []),
                "metadata_discrepancies": video_metadata.get("discrepancies", [])
            },
            "analysis": {
                "status": analysis_status,
                **sampling_info,
                "analyzed_frame_count": evidence_summary.get("analyzed_frames_count", 0),
                "skipped_frame_count": evidence_summary.get("skipped_frames_count", 0),
                "failed_frame_count": evidence_summary.get("failed_frames_count", 0)
            },
            "configuration": config_dict,
            "models": models_info,
            "frames": frames,
            "face_tracks": face_tracks,
            "temporal_analysis": temporal_analysis,
            "anomalies": anomalies,
            "evidence_summary": evidence_summary,
            "visualizations": visualizations,
            "warnings": warnings,
            "limitations": [
                "Phase 2 EfficientNet-B0 is an image classifier applied to sampled frames, not a dedicated trained video deepfake model.",
                "Temporal anomaly thresholds are configurable heuristics and have not been empirically validated on real video datasets.",
                "Face tracks are bounding-box associations (IoU and center distance) with identity_verified=False.",
                "Average frame probabilities do not represent calibrated video-level authenticity probabilities."
            ]
        })

        # Compute deterministic SHA-256 over canonical JSON payload before attaching integrity block
        canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        report_hash = hashlib.sha256(canonical_bytes).hexdigest()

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
