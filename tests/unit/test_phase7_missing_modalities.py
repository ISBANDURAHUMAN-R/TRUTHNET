import torch

from ml.multimodal_intelligence.evidence_fusion import ReliabilityAwareMultimodalFusion
from ml.multimodal_intelligence.models.fusion_mlp import BaselineFusionMLP


def test_unavailable_modalities_cannot_influence_fusion_outputs():
    for model in (
        BaselineFusionMLP(hidden_dim=32, dropout=0.0),
        ReliabilityAwareMultimodalFusion(embed_dim=32, num_heads=4, dropout=0.0),
    ):
        model.eval()
        f1 = {
            "image": torch.randn(1, 9),
            "video": torch.zeros(1, 8),
            "audio": torch.zeros(1, 12),
            "synchronization": torch.zeros(1, 7),
        }
        f2 = {
            "image": f1["image"].clone(),
            "video": torch.full((1, 8), 500.0),
            "audio": torch.full((1, 12), -500.0),
            "synchronization": torch.full((1, 7), 250.0),
        }
        mask = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        out1 = model(f1, mask)
        out2 = model(f2, mask)
        assert torch.allclose(out1["logits"], out2["logits"], atol=1e-5)


def test_all_unavailable_modalities_return_zeroed_unavailable_state():
    model = ReliabilityAwareMultimodalFusion(embed_dim=32, num_heads=4, dropout=0.0)
    model.eval()
    feats = {
        "image": torch.randn(1, 9),
        "video": torch.randn(1, 8),
        "audio": torch.randn(1, 12),
        "synchronization": torch.randn(1, 7),
    }
    out = model(feats, torch.zeros(1, 4))
    assert out["is_available"].tolist() == [False]
    assert torch.all(out["logits"] == 0.0)
    assert torch.all(out["fusion_weights"] == 0.0)
