import math
import torch
import pytest

from ml.multimodal_intelligence.uncertainty_estimator import UncertaintyEstimator
from ml.multimodal_intelligence.decision_engine import MultimodalDecisionEngine
from ml.multimodal_intelligence.models.fusion_mlp import BaselineFusionMLP


def test_uncertainty_entropy_bounds_and_mc_dropout():
    uniform = torch.tensor([[0.5, 0.5]])
    confident = torch.tensor([[0.99, 0.01]])

    u_uni = UncertaintyEstimator.from_probabilities(uniform)
    u_conf = UncertaintyEstimator.from_probabilities(confident)
    assert u_uni["normalized_entropy"][0].item() == pytest.approx(1.0, abs=1e-4)
    assert u_conf["normalized_entropy"][0].item() < 0.15

    model = BaselineFusionMLP(hidden_dim=32, dropout=0.3)
    feats = {
        "image": torch.randn(2, 9),
        "video": torch.randn(2, 8),
        "audio": torch.randn(2, 12),
        "synchronization": torch.randn(2, 7),
    }
    mask = torch.ones(2, 4)
    mc = UncertaintyEstimator.mc_dropout_predict(model, lambda m: m(feats, mask), num_samples=5)
    assert mc["mean_probabilities"].shape == (2, 2)
    assert mc["has_dropout_layers"] is True
    assert torch.isfinite(mc["epistemic_std"]).all()


def test_decision_engine_handles_inconclusive_and_untrained():
    dec = MultimodalDecisionEngine(authentic_threshold=0.7, manipulated_threshold=0.7, max_inconclusive_entropy=0.6)
    assert dec.decide(None, None, has_available_modality=False, model_trained=False)["decision"] == "analysis_unavailable"
    assert dec.decide(None, None, has_available_modality=True, model_trained=False)["decision"] == "insufficient_evidence"
    assert dec.decide({"authentic": 0.52, "manipulated": 0.48}, 0.99, True, True, 0.9)["decision"] == "inconclusive"
    assert dec.decide({"authentic": 0.1, "manipulated": 0.9}, 0.3, True, True, 0.9)["decision"] == "likely_manipulated"
