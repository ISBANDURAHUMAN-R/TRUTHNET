"""
TRUTHNET Phase 7D — Multimodal Decision Engine
Produces conservative, non-legal decision categories with explicit uncertainty
and missing-evidence guards.
"""

from typing import Dict, Any, Optional


DECISION_CATEGORIES = (
    "likely_authentic",
    "likely_manipulated",
    "inconclusive",
    "insufficient_evidence",
    "analysis_unavailable",
)


class MultimodalDecisionEngine:
    """Maps calibrated/uncalibrated probabilities, uncertainty, and availability to decision categories."""

    def __init__(
        self,
        authentic_threshold: float = 0.65,
        manipulated_threshold: float = 0.65,
        max_inconclusive_entropy: float = 0.75,
        min_reliability: float = 0.25,
    ):
        if not (0.5 <= authentic_threshold <= 1.0) or not (0.5 <= manipulated_threshold <= 1.0):
            raise ValueError("Decision thresholds must be in [0.5, 1.0].")
        if not (0.0 < max_inconclusive_entropy <= 1.0):
            raise ValueError("max_inconclusive_entropy must be in (0.0, 1.0].")
        self.authentic_threshold = authentic_threshold
        self.manipulated_threshold = manipulated_threshold
        self.max_inconclusive_entropy = max_inconclusive_entropy
        self.min_reliability = min_reliability

    def decide(
        self,
        probabilities: Optional[Dict[str, float]],
        normalized_entropy: Optional[float],
        has_available_modality: bool,
        model_trained: bool,
        overall_reliability: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not has_available_modality:
            return {
                "decision": "analysis_unavailable",
                "reason": "No usable modality evidence available.",
                "is_legal_conclusion": False,
            }

        if not model_trained or probabilities is None:
            return {
                "decision": "insufficient_evidence",
                "reason": "Trained multimodal fusion checkpoint unavailable; forensic evidence summary only.",
                "is_legal_conclusion": False,
            }

        if overall_reliability is not None and overall_reliability < self.min_reliability:
            return {
                "decision": "insufficient_evidence",
                "reason": f"Overall modality reliability ({overall_reliability:.3f}) below threshold ({self.min_reliability:.3f}).",
                "is_legal_conclusion": False,
            }

        if normalized_entropy is not None and normalized_entropy > self.max_inconclusive_entropy:
            return {
                "decision": "inconclusive",
                "reason": f"Predictive uncertainty (normalized entropy {normalized_entropy:.3f}) exceeds threshold.",
                "is_legal_conclusion": False,
            }

        p_auth = float(probabilities.get("authentic", 0.0))
        p_manip = float(probabilities.get("manipulated", 0.0))

        if p_manip >= self.manipulated_threshold:
            return {
                "decision": "likely_manipulated",
                "reason": f"Predicted manipulation probability ({p_manip:.3f}) >= threshold ({self.manipulated_threshold:.3f}).",
                "is_legal_conclusion": False,
            }
        if p_auth >= self.authentic_threshold:
            return {
                "decision": "likely_authentic",
                "reason": f"Predicted authenticity probability ({p_auth:.3f}) >= threshold ({self.authentic_threshold:.3f}).",
                "is_legal_conclusion": False,
            }

        return {
            "decision": "inconclusive",
            "reason": "Class probabilities do not cross decision thresholds.",
            "is_legal_conclusion": False,
        }
