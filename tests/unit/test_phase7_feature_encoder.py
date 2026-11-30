import os
import tempfile
import numpy as np
import torch
import pytest

from ml.multimodal_intelligence.evidence_adapter import EvidenceAdapter
from ml.multimodal_intelligence.feature_normalizer import TrainingOnlyFeatureNormalizer, FeatureNormalizerError
from ml.multimodal_intelligence.feature_encoder import MultimodalFeatureEncoder
from ml.multimodal_intelligence.image_encoder import VisualFeatureEncoder, VisualEncoderError
from ml.multimodal_intelligence.audio_encoder import AudioFeatureEncoder, AudioEncoderError
from ml.multimodal_intelligence.temporal_encoder import VideoTemporalEncoder


def test_training_only_normalizer_masks_missing_and_constant_features():
    feats = np.array([
        [10.0, 5.0, float("nan")],
        [20.0, 5.0, 4.0],
        [30.0, 5.0, 6.0],
    ], dtype=np.float32)
    mask = np.array([
        [True, True, False],
        [True, True, True],
        [True, True, True],
    ], dtype=bool)

    norm = TrainingOnlyFeatureNormalizer()
    with pytest.raises(FeatureNormalizerError):
        norm.transform(feats, mask)

    out, out_mask = norm.fit_transform(feats, mask)
    assert out.shape == (3, 3)
    assert out_mask[0, 2] == False
    assert out[0, 2] == 0.0  # Masked missing stays 0.0 and masked
    assert np.all(out[:, 1] == 0.0)  # Constant feature has std=1.0, mean=5.0 -> 0.0
    assert np.isfinite(out).all()

    state = norm.state_dict()
    restored = TrainingOnlyFeatureNormalizer().load_state_dict(state)
    out2, _ = restored.transform(feats, mask)
    assert np.allclose(out, out2)


def test_visual_and_audio_encoders_and_checkpoint_rejection():
    vis = VisualFeatureEncoder(embed_dim=32, pretrained_backbone=False)
    img = torch.randn(2, 3, 224, 224)
    v_emb, v_logits = vis(img)
    assert v_emb.shape == (2, 32)
    assert v_logits.shape == (2, 2)

    aud = AudioFeatureEncoder(embed_dim=32, n_mels=80)
    mel = torch.randn(2, 1, 80, 64)
    a_emb, a_logits = aud(mel)
    assert a_emb.shape == (2, 32)
    assert a_logits.shape == (2, 2)

    with pytest.raises(AudioEncoderError):
        aud(torch.randn(2, 1, 40, 64))

    with tempfile.TemporaryDirectory() as tmp:
        bad_ckpt = os.path.join(tmp, "untrained.pt")
        torch.save({"trained": False, "model_state_dict": {}}, bad_ckpt)
        with pytest.raises(VisualEncoderError):
            vis.load_phase2_checkpoint(bad_ckpt)
        with pytest.raises(AudioEncoderError):
            aud.load_phase5_checkpoint(bad_ckpt)


def test_video_temporal_encoder_gru_and_transformer_with_all_masked_row():
    for enc_type in ("gru", "transformer"):
        enc = VideoTemporalEncoder(input_dim=4, embed_dim=16, encoder_type=enc_type)
        seq = torch.randn(2, 5, 4)
        ts = torch.tensor([[0.0, 0.2, 0.4, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        mask = torch.tensor([[True, True, True, False, False], [False, False, False, False, False]])
        pooled, seq_out = enc(seq, valid_mask=mask, timestamps=ts)
        assert pooled.shape == (2, 16)
        assert seq_out.shape == (2, 5, 16)
        assert torch.isfinite(pooled).all()
        assert torch.all(pooled[1] == 0.0)


def test_multimodal_feature_encoder_collation():
    b1 = EvidenceAdapter.build_bundle(sample_id="s1")
    e1 = MultimodalFeatureEncoder.encode_bundle(b1, max_video_frames=8)
    batch = MultimodalFeatureEncoder.to_torch_batch([e1])
    assert batch["modality_mask"].shape == (1, 4)
    assert batch["temporal"]["sequence"].shape == (1, 8, 4)
    with pytest.raises(ValueError):
        MultimodalFeatureEncoder.to_torch_batch([])
