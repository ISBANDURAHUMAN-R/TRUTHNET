import torch

from ml.multimodal_intelligence.cross_modal_attention import BidirectionalCrossModalAttention


def test_bidirectional_attention_preserves_separate_modalities():
    bi = BidirectionalCrossModalAttention(embed_dim=32, num_heads=4, dropout=0.0)
    bi.eval()

    vis = torch.randn(2, 4, 32)
    aud = torch.randn(2, 6, 32)
    v_mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    a_mask = torch.tensor([[True, True, True, False, False, False], [False, False, False, False, False, False]])

    v_out, a_out, diag = bi(vis, aud, visual_mask=v_mask, audio_mask=a_mask, return_attention=True)
    assert v_out.shape == (2, 4, 32)
    assert a_out.shape == (2, 6, 32)
    assert torch.isfinite(v_out).all()
    assert torch.isfinite(a_out).all()
    assert torch.all(v_out[0, 2:] == 0.0)
    assert torch.all(a_out[1] == 0.0)
    assert "visual_to_audio_weights" in diag and "audio_to_visual_weights" in diag
