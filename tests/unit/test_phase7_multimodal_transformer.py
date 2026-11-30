import torch
import pytest

from ml.multimodal_intelligence.multimodal_transformer import MultimodalTransformer
from ml.multimodal_intelligence.cross_modal_attention import CrossModalAttentionError


def _make_batch(b: int = 2, t: int = 6):
    feats = {
        "image": torch.randn(b, 9),
        "video": torch.randn(b, 8),
        "audio": torch.randn(b, 12),
        "synchronization": torch.randn(b, 7),
    }
    t_seq = torch.randn(b, t, 4)
    t_ts = torch.linspace(0.0, 1.0, t).unsqueeze(0).expand(b, t)
    t_mask = torch.ones(b, t, dtype=torch.bool)
    return feats, t_seq, t_ts, t_mask


def test_multimodal_transformer_all_and_partial_modalities():
    model = MultimodalTransformer(embed_dim=32, num_heads=4, num_layers=2, ff_dim=64, dropout=0.0)
    model.eval()
    feats, t_seq, t_ts, t_mask = _make_batch(2, 6)

    # Row 0: all available; Row 1: audio only
    mod_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    out = model(feats, mod_mask, temporal_seq=t_seq, temporal_timestamps=t_ts, temporal_mask=t_mask)
    assert out["representation"].shape == (2, 32)
    assert out["logits"].shape == (2, 2)
    assert out["is_available"].tolist() == [True, True]
    assert torch.isfinite(out["logits"]).all()


def test_multimodal_transformer_all_unavailable_returns_zeroed_unavailable_state():
    model = MultimodalTransformer(embed_dim=32, num_heads=4, num_layers=1, ff_dim=64, dropout=0.0)
    model.eval()
    feats, t_seq, t_ts, t_mask = _make_batch(1, 4)
    mod_mask = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    out = model(feats, mod_mask, temporal_seq=t_seq, temporal_timestamps=t_ts, temporal_mask=t_mask)
    assert out["is_available"].tolist() == [False]
    assert torch.all(out["representation"] == 0.0)
    assert torch.all(out["logits"] == 0.0)


def test_multimodal_transformer_rejects_nan_inputs():
    model = MultimodalTransformer(embed_dim=32, num_heads=4)
    feats, _, _, _ = _make_batch(1, 4)
    feats["audio"][0, 0] = float("inf")
    with pytest.raises(CrossModalAttentionError):
        model(feats, torch.ones(1, 4))


def test_multimodal_transformer_eval_determinism_overflow_and_config_yaml():
    from ml.multimodal_intelligence.config import MultimodalConfig, MultimodalConfigError

    cfg = MultimodalConfig.from_yaml("experiments/configs/multimodal_transformer.yaml")
    assert cfg.fusion_embed_dim == 128
    with pytest.raises(MultimodalConfigError):
        MultimodalConfig(fusion_embed_dim=30, num_attention_heads=4)

    model = MultimodalTransformer(embed_dim=32, num_heads=4, max_temporal_tokens=4, dropout=0.2)
    model.eval()
    feats, t_seq, t_ts, t_mask = _make_batch(1, 4)
    mod_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    out_a = model(feats, mod_mask, temporal_seq=t_seq, temporal_timestamps=t_ts, temporal_mask=t_mask)
    out_b = model(feats, mod_mask, temporal_seq=t_seq, temporal_timestamps=t_ts, temporal_mask=t_mask)
    assert torch.allclose(out_a["logits"], out_b["logits"])

    # Empty temporal sequence (T=0) and constant features
    const_feats = {k: torch.ones_like(v) for k, v in feats.items()}
    out_empty = model(const_feats, mod_mask, temporal_seq=torch.zeros(1, 0, 4))
    assert torch.isfinite(out_empty["logits"]).all()

    # Overflow policy raises by default
    long_seq = torch.randn(1, 10, 4)
    with pytest.raises(CrossModalAttentionError):
        model(feats, mod_mask, temporal_seq=long_seq)
