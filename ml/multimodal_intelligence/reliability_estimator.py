"""
TRUTHNET Phase 7D — Modality Reliability Estimator
Estimates per-modality reliability from measurable quality, completeness, and model
availability. Explicitly labeled heuristic when not empirically calibrated.
Never equates input quality with probability of authenticity.
"""

from typing import Dict, Any
from ml.multimodal_intelligence.schemas import MultimodalFeatureBundle, ModalityEvidence


class ReliabilityEstimator:
    """Computes bounded [0, 1] heuristic reliability indicators per modality."""

    @staticmethod
    def estimate_modality(evidence: ModalityEvidence) -> Dict[str, Any]:
        if not evidence.is_available:
            return {
                "modality": evidence.modality,
                "availability_state": evidence.availability_state,
                "reliability_score": 0.0,
                "estimator_type": "heuristic",
                "factors": {
                    "available": False,
                    "signal_completeness": 0.0,
                    "trained_model_available": False,
                },
            }

        # Measure completeness from non-None forensic & quality measurements
        all_meas = {**evidence.forensic_measurements, **evidence.quality_measurements}
        total_keys = max(1, len(all_meas))
        present_keys = sum(1 for v in all_meas.values() if v is not None)
        completeness = present_keys / total_keys

        has_trained_model = evidence.model_probabilities is not None
        # Quality factor: bounded heuristic from quality_score or 0.5 baseline if unmeasured
        q_val = evidence.quality_measurements.get("quality_score")
        if q_val is None:
            q_factor = 0.5
        else:
            q_factor = max(0.0, min(1.0, float(q_val)))

        model_bonus = 0.2 if has_trained_model else 0.0
        score = max(0.0, min(1.0, 0.45 * completeness + 0.35 * q_factor + model_bonus))

        return {
            "modality": evidence.modality,
            "availability_state": evidence.availability_state,
            "reliability_score": round(score, 4),
            "estimator_type": "heuristic",
            "factors": {
                "available": True,
                "signal_completeness": round(completeness, 4),
                "quality_factor": round(q_factor, 4),
                "trained_model_available": has_trained_model,
            },
        }

    @classmethod
    def estimate_bundle(cls, bundle: MultimodalFeatureBundle) -> Dict[str, Any]:
        per_mod = {
            "image": cls.estimate_modality(bundle.image),
            "video": cls.estimate_modality(bundle.video),
            "audio": cls.estimate_modality(bundle.audio),
            "synchronization": cls.estimate_modality(bundle.synchronization),
        }
        available_scores = [
            v["reliability_score"] for v in per_mod.values() if v["factors"]["available"]
        ]
        overall = sum(available_scores) / len(available_scores) if available_scores else 0.0
        return {
            "estimator_type": "heuristic",
            "note": "Reliability scores reflect input completeness and quality, NOT authenticity probability.",
            "overall_reliability": round(overall, 4),
            "per_modality": per_mod,
        }
