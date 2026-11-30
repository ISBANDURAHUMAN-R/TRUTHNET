"""
TRUTHNET Phase 7F — Multimodal Forensic Report Generator
Produces versioned JSON reports with NaN/Inf sanitization and canonical non-circular SHA-256.
"""

import os
import json
import math
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List


def sanitize_multimodal_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_multimodal_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_multimodal_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_multimodal_json(obj.item())
    return obj


class MultimodalReportGenerator:
    """Constructs and exports versioned TRUTHNET Phase 7 JSON forensic reports."""

    SCHEMA_VERSION = "1.0"

    @classmethod
    def build_report(
        cls,
        input_hashes: Dict[str, Any],
        input_metadata: Dict[str, Any],
        modality_availability: Dict[str, str],
        individual_model_predictions: Dict[str, Any],
        forensic_measurements: Dict[str, Any],
        cross_modal_evidence: Dict[str, Any],
        learned_fusion_result: Dict[str, Any],
        reliability_assessment: Dict[str, Any],
        uncertainty: Dict[str, Any],
        calibration_status: Dict[str, Any],
        decision: Dict[str, Any],
        evidence_provenance: Dict[str, Any],
        attribution: Dict[str, Any],
        warnings: List[str],
        processing_errors: List[str],
        model_versions: Dict[str, Any],
        dataset_training_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = sanitize_multimodal_json({
            "report_id": str(uuid.uuid4()),
            "schema_version": cls.SCHEMA_VERSION,
            "project": "TRUTHNET",
            "phase": 7,
            "analysis_type": "multimodal_intelligence",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "input_hashes": input_hashes,
            "input_metadata": input_metadata,
            "modality_availability": modality_availability,
            "individual_model_predictions": individual_model_predictions,
            "forensic_measurements": forensic_measurements,
            "cross_modal_evidence": cross_modal_evidence,
            "learned_fusion_result": learned_fusion_result,
            "reliability_assessment": reliability_assessment,
            "uncertainty": uncertainty,
            "calibration_status": calibration_status,
            "decision": decision,
            "evidence_provenance": evidence_provenance,
            "attribution": attribution,
            "warnings": warnings,
            "processing_errors": processing_errors,
            "model_versions": model_versions,
            "dataset_training_metadata": dataset_training_metadata,
            "known_limitations": [
                "Multimodal fusion predictions are probabilistic indicators, not legal proof of authenticity or forgery.",
                "Attention weights and gradient attributions reflect model behavior, not causal proof.",
                "Real-world generalization requires held-out evaluation across diverse datasets and compression conditions.",
                "Missing or untrained modalities are excluded from learned fusion and never fabricated.",
            ],
        })

        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        report_hash = hashlib.sha256(canonical).hexdigest()
        payload["integrity"] = {
            "hash_algorithm": "sha256",
            "hashed_scope": "canonical_json_excluding_integrity_block",
            "report_sha256": report_hash,
        }
        return payload

    @staticmethod
    def save_json(report: Dict[str, Any], output_path: str, pretty: bool = True) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2 if pretty else None, allow_nan=False)
        return output_path
