import torch

from ml.multimodal_intelligence.evidence_fusion import (
    ReliabilityAwareMultimodalFusion,
    MultimodalFusionLoss,
)
from ml.multimodal_intelligence.models.fusion_mlp import BaselineFusionMLP


def test_fusion_loss_decreases_on_learnable_toy_dataset():
    torch.manual_seed(42)
    n = 32
    y = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n // 2, dtype=torch.long)])
    signal = (y.float() * 2.0 - 1.0).unsqueeze(-1)
    feats = {
        "image": signal.expand(n, 9) + 0.05 * torch.randn(n, 9),
        "video": signal.expand(n, 8) + 0.05 * torch.randn(n, 8),
        "audio": signal.expand(n, 12) + 0.05 * torch.randn(n, 12),
        "synchronization": signal.expand(n, 7) + 0.05 * torch.randn(n, 7),
    }
    mask = torch.ones(n, 4)

    for model in (
        BaselineFusionMLP(hidden_dim=32, dropout=0.0),
        ReliabilityAwareMultimodalFusion(embed_dim=32, num_heads=4, dropout=0.0),
    ):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        crit = MultimodalFusionLoss(aux_loss_weight=0.2)
        losses = []
        for _ in range(25):
            opt.zero_grad()
            out = model(feats, mask)
            loss = crit(out, y, modality_mask=mask)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        assert losses[-1] < losses[0] * 0.4
