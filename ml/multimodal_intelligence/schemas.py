"""
TRUTHNET Phase 7 — Multimodal Evidence & Feature Schemas
Strictly separates neural predictions, signal-processing measurements, quality metrics,
and provenance metadata. Prevents silent NaN/Inf propagation.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import math


MODALITY_STATES = ("available", "unavailable", "not_provided", "failed", "untrained")
SYNC_STATES = ("available", "unavailable", "not_applicable")


def sanitize_float(val: Any) -> Optional[float]:
    """Converts finite numeric values to float; returns None for NaN, Inf, or non-numeric."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


@dataclass
class FeatureMetadata:
    source_module: str
    source_model_version: Optional[str]
    feature_name: str
    feature_dim: int
    availability_state: str
    preprocessing_config: Dict[str, Any] = field(default_factory=dict)
    valid: bool = False
    reason: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_module": self.source_module,
            "source_model_version": self.source_model_version,
            "feature_name": self.feature_name,
            "feature_dim": self.feature_dim,
            "availability_state": self.availability_state,
            "preprocessing_config": self.preprocessing_config,
            "valid": self.valid,
            "reason": self.reason,
            "provenance": self.provenance,
        }


@dataclass
class ModalityEvidence:
    modality: str
    availability_state: str
    learned_embedding: Optional[List[float]] = None
    model_logits: Optional[List[float]] = None
    model_probabilities: Optional[Dict[str, float]] = None
    forensic_measurements: Dict[str, Optional[float]] = field(default_factory=dict)
    quality_measurements: Dict[str, Optional[float]] = field(default_factory=dict)
    temporal_sequence: Optional[List[List[float]]] = None
    temporal_timestamps: Optional[List[float]] = None
    temporal_mask: Optional[List[bool]] = None
    metadata: Optional[FeatureMetadata] = None

    @property
    def is_available(self) -> bool:
        return self.availability_state == "available"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "modality": self.modality,
            "availability_state": self.availability_state,
            "learned_embedding_dim": len(self.learned_embedding) if self.learned_embedding else 0,
            "model_logits": self.model_logits,
            "model_probabilities": self.model_probabilities,
            "forensic_measurements": self.forensic_measurements,
            "quality_measurements": self.quality_measurements,
            "temporal_sequence_length": len(self.temporal_sequence) if self.temporal_sequence else 0,
            "metadata": self.metadata.to_dict() if self.metadata else None,
        }


@dataclass
class MultimodalFeatureBundle:
    sample_id: str
    image: ModalityEvidence
    video: ModalityEvidence
    audio: ModalityEvidence
    synchronization: ModalityEvidence
    provenance: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def availability_summary(self) -> Dict[str, str]:
        return {
            "image": self.image.availability_state,
            "video": self.video.availability_state,
            "audio": self.audio.availability_state,
            "synchronization": self.synchronization.availability_state,
        }

    def available_modalities(self) -> List[str]:
        return [
            name for name, state in self.availability_summary().items()
            if state == "available"
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "availability": self.availability_summary(),
            "image": self.image.to_dict(),
            "video": self.video.to_dict(),
            "audio": self.audio.to_dict(),
            "synchronization": self.synchronization.to_dict(),
            "provenance": self.provenance,
            "warnings": self.warnings,
        }
