import torch

from ml.multimodal_intelligence.evidence_adapter import EvidenceAdapter
from ml.multimodal_intelligence.feature_encoder import MultimodalFeatureEncoder
from ml.multimodal_intelligence.models.cross_attention_fusion import CrossAttentionFusionModel
from ml.multimodal_intelligence.models.multimodal_transformer import MultimodalTransformer


def test_phase7a_to_phase7b_attention_pipeline_end_to_end():
    p3 = {
        "analysis_id": "p3-int",
        "analysis_status": "completed",
        "faces_detected": 1,
        "classifier_output": {"probabilities": {"REAL": 0.65, "FAKE": 0.35}},
        "artifact_metrics": {"boundary": {"boundary_discontinuity_score": 0.1}},
        "quality_assessment": {"blur_score": 100.0},
    }
    p4 = {
        "analysis_id": "p4-int",
        "analysis": {"status": "completed"},
        "frames": [
            {"timestamp_seconds": 0.0, "status": "analyzed", "face_detected": True, "probabilities": {"FAKE": 0.3}},
            {"timestamp_seconds": 0.4, "status": "analyzed", "face_detected": True, "probabilities": {"FAKE": 0.4}},
        ],
        "evidence_summary": {"analyzed_frames_count": 2, "skipped_frames_count": 0, "mean_fake_probability": 0.35},
    }
    p5 = {
        "analysis_id": "p5-int",
        "analysis": {"status": "completed"},
        "segments": [],
        "acoustic_features": {"spectral_centroid_mean": 1200.0},
        "quality_assessment": {"rms_mean": 0.05},
        "evidence_summary": {"analyzed_segments": 1},
    }

    bundle = EvidenceAdapter.build_bundle(sample_id="int-1", phase3_report=p3, phase4_report=p4, phase5_report=p5)
    encoded = MultimodalFeatureEncoder.encode_bundle(bundle, max_video_frames=8)
    batch = MultimodalFeatureEncoder.to_torch_batch([encoded])

    transformer = MultimodalTransformer(embed_dim=32, num_heads=4, num_layers=1, ff_dim=64, dropout=0.0)
    transformer.eval()
    t_out = transformer(
        features=batch["features"],
        modality_mask=batch["modality_mask"],
        temporal_seq=batch["temporal"]["sequence"],
        temporal_timestamps=batch["temporal"]["timestamps"],
        temporal_mask=batch["temporal"]["valid_mask"],
    )
    assert t_out["logits"].shape == (1, 2)
    assert t_out["is_available"].tolist() == [True]
    assert torch.isfinite(t_out["logits"]).all()

    fusion_attn = CrossAttentionFusionModel(embed_dim=32, num_heads=4, dropout=0.0)
    fusion_attn.eval()
    f_out = fusion_attn(
        features=batch["features"],
        modality_mask=batch["modality_mask"],
        temporal_seq=batch["temporal"]["sequence"],
        temporal_timestamps=batch["temporal"]["timestamps"],
        temporal_mask=batch["temporal"]["valid_mask"],
    )
    assert f_out["logits"].shape == (1, 2)
    assert torch.isfinite(f_out["logits"]).all()
