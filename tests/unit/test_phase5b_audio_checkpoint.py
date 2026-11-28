"""
TRUTHNET Phase 5B — Unit Tests for Audio Checkpoint Manager & Restoration
"""

import os
import tempfile
import torch
import pytest

from ml.audio_forensics.audio_classifier import LogMelAudioCNN
from ml.audio_forensics.audio_checkpoint_manager import AudioCheckpointManager, AudioCheckpointError


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def test_checkpoint_save_restore_and_prediction_consistency(temp_dir):
    ckpt_dir = os.path.join(temp_dir, "audio_ckpts")
    mgr = AudioCheckpointManager(checkpoint_dir=ckpt_dir, metric_name="val_loss", mode="min")

    model = LogMelAudioCNN(num_classes=2, n_mels=80)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")

    # Save epoch 1
    saved = mgr.save_checkpoint(
        epoch=1,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics={"val_loss": 0.42},
        feature_config={"target_sample_rate": 16000, "n_mels": 80},
        training_config={"epochs": 5},
        training_history=[{"epoch": 1, "val_loss": 0.42}],
        early_stopping_counter=0
    )
    assert os.path.exists(saved["best"])
    assert os.path.exists(saved["latest"])

    # Deterministic input prediction before reload
    model.eval()
    x = torch.randn(1, 1, 80, 100)
    with torch.no_grad():
        out_before = model(x)

    # Restore into fresh model & optimizer
    restored_model = LogMelAudioCNN(num_classes=2, n_mels=80)
    restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(restored_opt, mode="min")

    state = mgr.load_checkpoint(
        saved["best"], restored_model, restored_opt, restored_sched,
        expected_arch="logmel_cnn", expected_n_mels=80, expected_sample_rate=16000
    )
    assert state["epoch"] == 1
    assert state["best_metric"] == 0.42
    assert len(state["training_history"]) == 1

    restored_model.eval()
    with torch.no_grad():
        out_after = restored_model(x)
    assert torch.allclose(out_before, out_after, atol=1e-6)


def test_checkpoint_rejection_rules(temp_dir):
    mgr = AudioCheckpointManager(checkpoint_dir=temp_dir)
    model = LogMelAudioCNN()

    # 1. Epoch < 1 rejected
    opt = torch.optim.AdamW(model.parameters())
    with pytest.raises(AudioCheckpointError):
        mgr.save_checkpoint(0, model, opt, None, {"val_loss": 0.5}, {}, {}, [], 0)

    # 2. Corrupt file rejected
    corrupt = os.path.join(temp_dir, "corrupt.pt")
    open(corrupt, "wb").write(b"BAD_BYTES")
    with pytest.raises(AudioCheckpointError):
        mgr.load_checkpoint(corrupt, model)

    # 3. Incompatible architecture & n_mels rejected
    bad_arch = os.path.join(temp_dir, "bad_arch.pt")
    torch.save({
        "trained": True,
        "epoch": 1,
        "model_architecture": {"model_name": "efficientnet_b0", "label_mapping": {"BONAFIDE": 0, "SPOOF": 1}},
        "class_mapping": {"BONAFIDE": 0, "SPOOF": 1},
        "feature_config": {"n_mels": 80, "target_sample_rate": 16000},
        "model_state_dict": model.state_dict()
    }, bad_arch)
    with pytest.raises(AudioCheckpointError):
        mgr.load_checkpoint(bad_arch, model, expected_arch="logmel_cnn")
