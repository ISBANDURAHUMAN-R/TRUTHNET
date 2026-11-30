import torch
import torch.nn as nn

from ml.multimodal_intelligence.multimodal_transformer import MultimodalTransformer


def test_gradients_flow_through_projections_attention_and_classifier():
    torch.manual_seed(42)
    model = MultimodalTransformer(embed_dim=32, num_heads=4, num_layers=2, ff_dim=64, dropout=0.0)
    model.train()

    feats = {
        "image": torch.randn(4, 9),
        "video": torch.randn(4, 8),
        "audio": torch.randn(4, 12),
        "synchronization": torch.randn(4, 7),
    }
    mod_mask = torch.ones(4, 4)
    t_seq = torch.randn(4, 5, 4)
    t_ts = torch.linspace(0.0, 1.0, 5).unsqueeze(0).expand(4, 5)
    t_mask = torch.ones(4, 5, dtype=torch.bool)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    out = model(feats, mod_mask, temporal_seq=t_seq, temporal_timestamps=t_ts, temporal_mask=t_mask)
    loss = nn.CrossEntropyLoss()(out["logits"], labels)
    loss.backward()

    checked_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
            checked_params += 1
    assert checked_params > 0
