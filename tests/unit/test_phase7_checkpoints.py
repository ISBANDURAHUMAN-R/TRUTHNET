import os
import tempfile
import torch
import pytest

from ml.multimodal_intelligence.checkpoint_manager import (
    MultimodalCheckpointManager,
    MultimodalCheckpointError,
)
from ml.multimodal_intelligence.evidence_fusion import ReliabilityAwareMultimodalFusion


def test_checkpoint_save_load_and_rejection():
    model = ReliabilityAwareMultimodalFusion(embed_dim=32, num_heads=4, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    arch_cfg = {"architecture": "reliability_aware_fusion", "embed_dim": 32, "num_heads": 4}
    f_dims = {"image": 9, "video": 8, "audio": 12, "synchronization": 7}

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = os.path.join(tmp, "model.pt")
        MultimodalCheckpointManager.save_checkpoint(
            path=ckpt_path,
            model=model,
            optimizer=opt,
            scheduler=None,
            epoch=3,
            best_metric=0.25,
            arch_config=arch_cfg,
            feature_dims=f_dims,
            normalizers_state={},
            manifest_hash="abc123",
            training_config={"lr": 1e-3},
            trained=True,
        )

        restored = ReliabilityAwareMultimodalFusion(embed_dim=32, num_heads=4, dropout=0.0)
        ckpt = MultimodalCheckpointManager.load_checkpoint(
            ckpt_path,
            model=restored,
            expected_architecture="reliability_aware_fusion",
            expected_feature_dims=f_dims,
        )
        assert ckpt["epoch"] == 3
        assert ckpt["dataset_manifest_hash"] == "abc123"

        with pytest.raises(MultimodalCheckpointError):
            MultimodalCheckpointManager.load_checkpoint(ckpt_path, expected_architecture="baseline_mlp")

        untrained_path = os.path.join(tmp, "untrained.pt")
        MultimodalCheckpointManager.save_checkpoint(
            path=untrained_path,
            model=model,
            optimizer=None,
            scheduler=None,
            epoch=0,
            best_metric=1.0,
            arch_config=arch_cfg,
            feature_dims=f_dims,
            normalizers_state={},
            manifest_hash=None,
            training_config={},
            trained=False,
        )
        with pytest.raises(MultimodalCheckpointError):
            MultimodalCheckpointManager.load_checkpoint(untrained_path, require_trained=True)
