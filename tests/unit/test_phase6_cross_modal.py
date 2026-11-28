"""
TRUTHNET Phase 6 — Unit Tests for Cross-Modal Evidence Fusion & Reporting
"""

import json
from ml.av_forensics.evidence_fusion import EvidenceFusionEngine
from ml.av_forensics.report_generator import AVReportGenerator


def test_evidence_fusion_outcomes_and_missing_modalities():
    fusion = EvidenceFusionEngine()

    # 1. Both audio and landmarks unavailable -> analysis_unavailable
    r_unavail = fusion.fuse("unavailable", "mouth_landmarks_unavailable", [], audio_model_available=False)
    assert r_unavail["outcome_category"] == "analysis_unavailable"
    assert "audio_stream" in r_unavail["missing_modalities"]
    assert "mouth_landmarks" in r_unavail["missing_modalities"]
    assert "trained_audio_classifier" in r_unavail["missing_modalities"]

    # 2. Consistent reliable sync -> no_significant_anomaly_observed
    tr_ok = [{
        "track_id": "track_0001",
        "global_alignment": {"status": "success", "reliability": "moderate_or_high", "offset_seconds": 0.04},
        "local_alignment": {"offset_shift_events": []}
    }]
    r_ok = fusion.fuse("available", "available", tr_ok, audio_model_available=False)
    assert r_ok["outcome_category"] == "no_significant_anomaly_observed"

    # 3. Significant offset -> potential_sync_anomaly
    tr_anom = [{
        "track_id": "track_0001",
        "global_alignment": {"status": "success", "reliability": "moderate_or_high", "offset_seconds": 0.45},
        "local_alignment": {"offset_shift_events": []}
    }]
    r_anom = fusion.fuse("available", "available", tr_anom, audio_model_available=False)
    assert r_anom["outcome_category"] == "potential_sync_anomaly"
    assert len(r_anom["sync_anomaly_signals"]) == 1


def test_av_report_non_circular_hash_and_nan():
    rep = AVReportGenerator.build_report(
        video_metadata={"filename": "v.mp4", "sha256": "vhash"},
        audio_metadata={"sha256": "ahash"},
        config_dict={},
        landmark_backend="none_unavailable",
        model_metadata={},
        timeline_info={},
        speech_activity={"status": "success"},
        track_analyses=[],
        cross_modal_evidence=[],
        fusion_result={"outcome_category": "insufficient_evidence", "missing_modalities": ["mouth_landmarks"], "nan_field": float("nan")},
        visualizations=[],
        warnings=[],
        processing_duration_seconds=0.5,
        analysis_status="partial"
    )
    assert rep["evidence_fusion"]["nan_field"] is None
    assert len(rep["integrity"]["report_sha256"]) == 64
    json.dumps(rep, allow_nan=False)
