from ml.multimodal_intelligence.pipeline import MultimodalIntelligencePipeline


def test_inference_honestly_reports_untrained_without_checkpoint():
    pipe = MultimodalIntelligencePipeline(checkpoint_path=None, device="cpu")
    p3 = {
        "analysis_status": "completed",
        "faces_detected": 1,
        "classifier_output": {"probabilities": {"REAL": 0.8, "FAKE": 0.2}},
        "quality_assessment": {"overall_quality_score": 0.9},
    }
    report = pipe.analyze(phase3_report=p3)
    assert report["learned_fusion_result"]["inference_status"] == "unavailable_untrained_model"
    assert report["learned_fusion_result"]["probabilities"] is None
    assert report["decision"]["decision"] == "insufficient_evidence"
    assert "report_sha256" in report["integrity"]


def test_inference_all_unavailable_returns_analysis_unavailable():
    pipe = MultimodalIntelligencePipeline(checkpoint_path=None, device="cpu")
    report = pipe.analyze()
    assert report["decision"]["decision"] == "analysis_unavailable"
