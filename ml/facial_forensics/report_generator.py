"""
TRUTHNET Phase 3 — Structured Forensic Report Generator
Builds versioned, strictly JSON-serializable forensic reports with NaN/Inf sanitization,
SHA-256 chain of custody, explicit unavailable states, and scientific disclaimers.
"""

import os
import json
import math
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional


def sanitize_for_json(obj: Any) -> Any:
    """Recursively converts NaN/Inf floats to None and numpy scalars to Python primitives."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_for_json(obj.item())
    return obj


class ForensicReportGenerator:
    """Constructs and exports versioned TRUTHNET Phase 3 JSON forensic reports."""

    SCHEMA_VERSION = "1.0"

    @classmethod
    def build_report(
        cls,
        filename: str,
        image_sha256: str,
        image_width: int,
        image_height: int,
        analysis_status: str,
        faces_detected: int,
        face_analysis: List[Dict[str, Any]],
        classifier_output: Dict[str, Any],
        grad_cam_summary: Dict[str, Any],
        artifact_metrics: Dict[str, Any],
        quality_assessment: Dict[str, Any],
        visualizations: List[Dict[str, str]],
        warnings: List[str],
        reproducibility: Dict[str, Any]
    ) -> Dict[str, Any]:
        limitations = list(quality_assessment.get("limitations", []))
        limitations.extend([
            "Grad-CAM visualizes neural model attention, not confirmed physical manipulation.",
            "Boundary, FFT, and texture metrics are exploratory indicators, not standalone proof.",
            "Natural facial asymmetry and compression artifacts do not establish forgery."
        ])

        raw_report = {
            "schema_version": cls.SCHEMA_VERSION,
            "project": "TRUTHNET",
            "phase": 3,
            "analysis_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "input": {
                "filename": filename,
                "image_sha256": image_sha256,
                "image_width": image_width,
                "image_height": image_height
            },
            "analysis_status": analysis_status,
            "faces_detected": faces_detected,
            "face_analysis": face_analysis,
            "classifier_output": classifier_output,
            "grad_cam_summary": grad_cam_summary,
            "artifact_metrics": artifact_metrics,
            "quality_assessment": quality_assessment,
            "visualizations": visualizations,
            "warnings": warnings,
            "reproducibility": reproducibility,
            "forensic_notes": {
                "model_attention": "Grad-CAM represents model attention and does not prove manipulation.",
                "statistical_signals": "Artifact measurements are exploratory statistical indicators and require validation.",
                "limitations": limitations,
                "conclusion": "This analysis is an evidence-based assessment, not proof of authenticity or forgery."
            }
        }
        return sanitize_for_json(raw_report)

    @staticmethod
    def save_json(report: Dict[str, Any], output_path: str, pretty: bool = True) -> str:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2 if pretty else None, allow_nan=False)
        return output_path
