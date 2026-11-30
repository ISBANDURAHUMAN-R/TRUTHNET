import torch

from ml.multimodal_intelligence.evidence_fusion import ReliabilityAwareMultimodalFusion
from ml.multimodal_intelligence.attribution import FeatureAttributionEngine, ModalityAblationAnalyzer


def test_gradient_attribution_ig_and_modality_ablation():
    model = ReliabilityAwareMultimodalFusion(embed_dim=32, num_heads=4, dropout=0.0)
    model.eval()
    feats = {
        "image": torch.randn(1, 9),
        "video": torch.randn(1, 8),
        "audio": torch.randn(1, 12),
        "synchronization": torch.randn(1, 7),
    }
    mask = torch.tensor([[1.0, 0.0, 1.0, 0.0]])  # Only image and audio available

    gx = FeatureAttributionEngine.gradient_x_input(model, feats, mask)
    assert len(gx["per_feature_attribution"]["image"]) == 9
    assert gx["per_modality_importance"]["video"] is None
    assert gx["per_modality_importance"]["image"] is not None

    ig = FeatureAttributionEngine.integrated_gradients(model, feats, mask, steps=6)
    assert ig["per_modality_importance"]["audio"] is not None
    assert ig["per_modality_importance"]["synchronization"] is None

    abl = ModalityAblationAnalyzer.run_ablation(model, feats, mask)
    assert abl["status"] == "completed"
    assert abl["ablations"]["image"]["status"] == "evaluated"
    assert abl["ablations"]["video"]["status"] == "unavailable"
