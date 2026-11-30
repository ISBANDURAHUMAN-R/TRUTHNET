import torch
import pytest

from ml.multimodal_intelligence.cross_modal_attention import CrossModalAttention, CrossModalAttentionError


def test_cross_attention_shapes_and_diagnostics():
    attn = CrossModalAttention(embed_dim=32, num_heads=4, dropout=0.0)
    attn.eval()
    q = torch.randn(2, 5, 32)
    k = torch.randn(2, 7, 32)
    v = torch.randn(2, 7, 32)

    out, weights = attn(q, k, v, return_attention=False)
    assert out.shape == (2, 5, 32)
    assert weights is None
    assert torch.isfinite(out).all()

    out2, weights2 = attn(q, k, v, return_attention=True)
    assert weights2.shape == (2, 5, 7)
    assert torch.allclose(out, out2, atol=1e-5)


def test_cross_attention_rejects_invalid_dims_and_nan():
    with pytest.raises(CrossModalAttentionError):
        CrossModalAttention(embed_dim=30, num_heads=4)

    attn = CrossModalAttention(embed_dim=32, num_heads=4)
    q_bad = torch.randn(2, 5, 16)
    k = torch.randn(2, 5, 32)
    with pytest.raises(CrossModalAttentionError):
        attn(q_bad, k, k)

    q_nan = torch.randn(2, 5, 32)
    q_nan[0, 0, 0] = float("nan")
    with pytest.raises(CrossModalAttentionError):
        attn(q_nan, k, k)
