"""
TRUTHNET Phase 5B — Unit Tests for Audio Training Engine & Dataset Validation
"""

import os
import json
import tempfile
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytest

from ml.datasets.dataset_manifest import DatasetManifest, ForensicSample, ModalityType, ForensicLabel
from ml.audio_forensics.audio_dataset_validator import validate_audio_manifest
from ml.audio_forensics.audio_training_engine import AudioTrainingEngine, AudioTrainingConfig


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def _make_loader(n_samples: int = 8, n_mels: int = 80, t_frames: int = 100, batch_size: int = 4):
    torch.manual_seed(42)
    x = torch.zeros((n_samples, 1, n_mels, t_frames), dtype=torch.float32)
    y = torch.zeros((n_samples,), dtype=torch.long)
    for i in range(n_samples):
        if i % 2 == 0:
            x[i] = -1.0 + 0.05 * torch.randn((1, n_mels, t_frames))
            y[i] = 0
        else:
            x[i] = 1.0 + 0.05 * torch.randn((1, n_mels, t_frames))
            y[i] = 1
    metas = torch.zeros((n_samples,), dtype=torch.long)

    class _Wrapped(TensorDataset):
        def __getitem__(self, idx):
            xi, yi, mi = super().__getitem__(idx)
            return xi, int(yi.item()), {"sample_id": f"s_{idx}"}

    ds = _Wrapped(x, y, metas)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def test_audio_training_loss_reduction_and_history(temp_dir):
    train_loader = _make_loader(n_samples=8, batch_size=4)
    val_loader = _make_loader(n_samples=4, batch_size=4)

    cfg = AudioTrainingConfig(
        epochs=4,
        batch_size=4,
        learning_rate=0.01,
        checkpoint_dir=os.path.join(temp_dir, "ckpts"),
        device="cpu",
        early_stopping_enabled=False
    )
    engine = AudioTrainingEngine(config=cfg)
    summary = engine.fit(train_loader, val_loader)

    assert summary["epochs_completed"] == 4
    assert summary["history"][-1]["train_loss"] < summary["history"][0]["train_loss"]
    assert os.path.exists(os.path.join(cfg.checkpoint_dir, "history.json"))
    assert os.path.exists(os.path.join(cfg.checkpoint_dir, "history.csv"))
    assert os.path.exists(os.path.join(cfg.checkpoint_dir, "training_summary.json"))


def test_audio_training_numerical_stability_guards(temp_dir):
    cfg = AudioTrainingConfig(epochs=1, checkpoint_dir=os.path.join(temp_dir, "ckpts"), device="cpu")
    engine = AudioTrainingEngine(config=cfg)

    # Empty loader
    empty_loader = DataLoader([], batch_size=2)
    with pytest.raises(ValueError):
        engine.train_epoch(empty_loader)

    # NaN input
    bad_x = torch.full((2, 1, 80, 50), float("nan"))
    bad_y = torch.tensor([0, 1])
    with pytest.raises(ValueError):
        engine._validate_batch(bad_x, bad_y)

    # Invalid label
    good_x = torch.randn((2, 1, 80, 50))
    bad_lbl = torch.tensor([0, 5])
    with pytest.raises(ValueError):
        engine._validate_batch(good_x, bad_lbl)


def test_audio_early_stopping(temp_dir):
    train_loader = _make_loader(n_samples=4, batch_size=4)
    val_loader = _make_loader(n_samples=4, batch_size=4)

    cfg = AudioTrainingConfig(
        epochs=10,
        batch_size=4,
        learning_rate=0.0,  # Zero LR -> val_loss cannot improve
        early_stopping_enabled=True,
        early_stopping_patience=2,
        early_stopping_min_epochs=2,
        checkpoint_dir=os.path.join(temp_dir, "es_ckpts"),
        device="cpu"
    )
    engine = AudioTrainingEngine(config=cfg)
    summary = engine.fit(train_loader, val_loader)
    assert summary["stopped_early"] is True
    assert summary["epochs_completed"] < 10


def test_dataset_validator_speaker_disjoint_and_leakage(temp_dir):
    # Create dummy audio files
    files = []
    for i in range(4):
        p = os.path.join(temp_dir, f"a_{i}.wav")
        open(p, "wb").write(b"RIFF0000WAVE")
        files.append(p)

    # 1. Valid speaker-disjoint manifest
    m_ok = DatasetManifest(name="ValidAudio")
    m_ok.add_sample(ForensicSample("s0", files[0], "h0", ModalityType.AUDIO, ForensicLabel.REAL, "Auth", "ASV", "spk_1", "train"))
    m_ok.add_sample(ForensicSample("s1", files[1], "h1", ModalityType.AUDIO, ForensicLabel.FAKE, "TTS", "ASV", "spk_2", "val"))
    m_ok.add_sample(ForensicSample("s2", files[2], "h2", ModalityType.AUDIO, ForensicLabel.FAKE, "TTS", "ASV", "spk_3", "test"))
    p_ok = os.path.join(temp_dir, "ok.json")
    m_ok.export_json(p_ok)
    rep_ok = validate_audio_manifest(p_ok, strict_speaker_disjoint=True)
    assert rep_ok["valid"] is True
    assert rep_ok["speaker_disjoint_verified"] is True

    # 2. Speaker overlap between train and test -> rejected under strict mode
    m_ov = DatasetManifest(name="OverlapAudio")
    m_ov.add_sample(ForensicSample("s0", files[0], "h0", ModalityType.AUDIO, ForensicLabel.REAL, "Auth", "ASV", "spk_1", "train"))
    m_ov.add_sample(ForensicSample("s1", files[1], "h1", ModalityType.AUDIO, ForensicLabel.FAKE, "TTS", "ASV", "spk_1", "test"))
    p_ov = os.path.join(temp_dir, "ov.json")
    m_ov.export_json(p_ov)
    rep_ov = validate_audio_manifest(p_ov, strict_speaker_disjoint=True)
    assert rep_ov["valid"] is False
    assert "spk_1" in rep_ov["speaker_overlaps"]["train_test"]

    # 3. Missing speaker ID -> unverified under strict mode
    m_ms = DatasetManifest(name="MissingSpk")
    m_ms.add_sample(ForensicSample("s0", files[0], "h0", ModalityType.AUDIO, ForensicLabel.REAL, "Auth", "ASV", "", "train"))
    p_ms = os.path.join(temp_dir, "ms.json")
    m_ms.export_json(p_ms)
    rep_ms = validate_audio_manifest(p_ms, strict_speaker_disjoint=True)
    assert rep_ms["valid"] is False
    assert rep_ms["speaker_disjoint_verified"] is False
