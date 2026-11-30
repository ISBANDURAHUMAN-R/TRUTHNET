from ml.multimodal_intelligence.evidence_adapter import EvidenceAdapter
from ml.multimodal_intelligence.reliability_estimator import ReliabilityEstimator


def test_reliability_estimator_heuristic_and_missing_modalities():
    bundle = EvidenceAdapter.build_bundle(
        sample_id="rel-1",
        phase3_report={
            "analysis_status": "completed",
            "faces_detected": 1,
            "classifier_output": {"probabilities": {"REAL": 0.9, "FAKE": 0.1}},
            "artifact_metrics": {"boundary": {"boundary_discontinuity_score": 0.05}},
            "quality_assessment": {"overall_quality_score": 0.95},
        },
    )
    rel = ReliabilityEstimator.estimate_bundle(bundle)
    assert rel["estimator_type"] == "heuristic"
    assert rel["per_modality"]["image"]["factors"]["available"] is True
    assert rel["per_modality"]["image"]["reliability_score"] > 0.5
    assert rel["per_modality"]["audio"]["reliability_score"] == 0.0
    assert rel["per_modality"]["audio"]["factors"]["available"] is False
