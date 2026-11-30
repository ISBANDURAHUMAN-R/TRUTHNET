import torch

from ml.multimodal_intelligence.cross_modal_attention import CrossModalAttention
from ml.multimodal_intelligence.multimodal_transformer import MultimodalTransformer


def test_padded_tokens_do_not_influence_valid_tokens():
    attn = CrossModalAttention(embed_dim=32, num_heads=4, dropout=0.0)
    attn.eval()

    q = torch.randn(1, 3, 32)
    k1 = torch.randn(1, 5, 32)
    k2 = k1.clone()
    k2[:, 3:, :] = 9999.0  # Extreme values in masked-out positions
    k_mask = torch.tensor([[True, True, True, False, False]])

    out1, _ = attn(q, k1, k1, key_valid_mask=k_mask)
    out2, _ = attn(q, k2, k2, key_valid_mask=k_mask)
    assert torch.allclose(out1, out2, atol=1e-5)


def test_unavailable_modality_values_do_not_leak_in_transformer():
    model = MultimodalTransformer(embed_dim=32, num_heads=4, num_layers=1, ff_dim=64, dropout=0.0)
    model.eval()

    feats1 = {
        "image": torch.randn(1, 9),
        "video": torch.zeros(1, 8),
        "audio": torch.zeros(1, 12),
        "synchronization": torch.zeros(1, 7),
    }
    feats2 = {
        "image": feats1["image"].clone(),
        "video": torch.full((1, 8), 100.0),
        "audio": torch.full((1, 12), -100.0),
        "synchronization": torch.full((1, 7), 50.0),
    }
    # Only image is marked available
    mod_mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    out1 = model(feats1, mod_mask)
    out2 = model(feats2, mod_mask)
    assert torch.allclose(out1["logits"], out2["logits"], atol=1e-5)
