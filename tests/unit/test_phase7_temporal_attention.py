import torch

from ml.multimodal_intelligence.cross_modal_attention import TemporalCrossModalAttention


def test_temporal_attention_unequal_lengths_and_timestamp_modes():
    t_attn = TemporalCrossModalAttention(embed_dim=32, num_heads=4, dropout=0.0)
    t_attn.eval()

    vis_seq = torch.randn(2, 5, 32)
    aud_seq = torch.randn(2, 11, 32)
    vis_ts = torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.5, 1.0, 0.0, 0.0]])
    aud_ts = torch.linspace(0.0, 1.0, 11).unsqueeze(0).expand(2, 11)
    vis_mask = torch.tensor([[True, True, True, True, True], [True, True, True, False, False]])
    aud_mask = torch.ones(2, 11, dtype=torch.bool)

    out_ts, meta_ts = t_attn(
        vis_seq, aud_seq,
        visual_timestamps=vis_ts, audio_timestamps=aud_ts,
        visual_mask=vis_mask, audio_mask=aud_mask,
    )
    assert out_ts.shape == (2, 5, 32)
    assert meta_ts["alignment_mode"] == "timestamp_encoded"
    assert torch.all(out_ts[1, 3:] == 0.0)
    assert torch.isfinite(out_ts).all()

    out_seq, meta_seq = t_attn(vis_seq, aud_seq, visual_mask=vis_mask, audio_mask=aud_mask)
    assert meta_seq["alignment_mode"] == "sequence_level"
    assert torch.isfinite(out_seq).all()
