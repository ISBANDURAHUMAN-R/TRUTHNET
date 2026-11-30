import pytest

from ml.multimodal_intelligence.evidence_adapter import EvidenceAdapter


def test_evidence_adapter_all_not_provided():
    bundle = EvidenceAdapter.build_bundle(sample_id="empty_sample")
    assert bundle.availability_summary() == {
        "image": "not_provided",
        "video": "not_provided",
        "audio": "not_provided",
        "synchronization": "not_applicable",
    }


def test_evidence_adapter_consumes_phase2_to_6_reports():
    p3 = {
        "analysis_id": "p3-1",
        "analysis_status": "completed",
        "faces_detected": 1,
        "input": {"image_sha256": "abc"},
        "classifier_output": {
            "probabilities": {"REAL": 0.7, "FAKE": 0.3},
            "raw_logits": [0.8, -0.05],
            "model_version": "efficientnet_b0",
        },
        "artifact_metrics": {
            "boundary": {"boundary_discontinuity_score": 0.12},
            "frequency": {"high_frequency_ratio": 0.25},
            "texture": {"face_background_texture_ratio": 1.1},
        },
        "quality_assessment": {"blur_score": 120.0, "brightness": 110.0, "overall_quality_score": 0.9},
    }
    p4 = {
        "analysis_id": "p4-1",
        "analysis": {"status": "completed"},
        "video": {"sha256": "vhash", "duration_seconds": 2.0},
        "models": [{"model_name": "efficientnet_b0"}],
        "frames": [
            {"timestamp_seconds": 0.0, "status": "analyzed", "face_detected": True, "probabilities": {"FAKE": 0.2}, "quality": {"blur_score": 100.0}},
            {"timestamp_seconds": 0.5, "status": "analyzed", "face_detected": True, "probabilities": {"FAKE": 0.4}, "quality": {"blur_score": 95.0}},
        ],
        "temporal_analysis": {"probability_std": 0.1, "max_consecutive_delta": 0.2},
        "anomalies": [],
        "face_tracks": [{"track_id": 0}],
        "evidence_summary": {"analyzed_frames_count": 2, "skipped_frames_count": 0, "mean_fake_probability": 0.3},
    }
    p5 = {
        "analysis_id": "p5-1",
        "analysis": {"status": "completed"},
        "audio": {"sha256": "ahash"},
        "models": [{"model_version": None}],
        "segments": [{"model_inference": {"inference_status": "unavailable_untrained_model", "probabilities": None}}],
        "acoustic_features": {"spectral_centroid_mean": 1400.0, "hf_energy_ratio": 0.05},
        "quality_assessment": {"rms_mean": 0.1, "silence_ratio": 0.1, "clipping_ratio": 0.0},
        "evidence_summary": {"analyzed_segments": 1},
        "artifacts": [],
    }
    p6 = {
        "report_id": "p6-1",
        "analysis_status": "mouth_landmarks_unavailable",
        "track_synchronization": [],
        "cross_modal_evidence": [],
        "evidence_fusion": {"outcome": "insufficient_evidence"},
    }

    bundle = EvidenceAdapter.build_bundle(
        sample_id="full-1",
        phase3_report=p3,
        phase4_report=p4,
        phase5_report=p5,
        phase6_report=p6,
    )
    assert bundle.image.availability_state == "available"
    assert bundle.video.availability_state == "available"
    assert len(bundle.video.temporal_sequence) == 2
    assert bundle.audio.availability_state == "available"
    assert bundle.audio.model_probabilities is None  # Honest: untrained audio classifier
    assert bundle.synchronization.availability_state == "unavailable"
