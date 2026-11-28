"""
TRUTHNET Phase 5B — Integration Tests for Audio Training & Resume CLI
"""

import os
import sys
import json
import wave
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pytest

from ml.datasets.dataset_manifest import DatasetManifest, ForensicSample, ModalityType, ForensicLabel
from ml.preprocessing.audio_preprocessor import AudioPreprocessor


REPO_ROOT = str(Path(__file__).resolve().parents[2])


def _write_wav(path: str, freq: float, sr: int = 16000, dur: float = 1.0):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    pcm = (0.4 * np.sin(2.0 * np.pi * freq * t) * 32767).astype(np.int16).tobytes()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


@pytest.fixture
def synthetic_audio_manifest():
    with tempfile.TemporaryDirectory() as td:
        manifest = DatasetManifest(name="SyntheticAudioTrainTest")
        specs = [
            ("tr_0", 220.0, ForensicLabel.REAL, "spk_tr_1", "train"),
            ("tr_1", 880.0, ForensicLabel.FAKE, "spk_tr_2", "train"),
            ("tr_2", 240.0, ForensicLabel.REAL, "spk_tr_3", "train"),
            ("tr_3", 920.0, ForensicLabel.FAKE, "spk_tr_4", "train"),
            ("va_0", 230.0, ForensicLabel.REAL, "spk_va_1", "val"),
            ("va_1", 900.0, ForensicLabel.FAKE, "spk_va_2", "val"),
            ("te_0", 235.0, ForensicLabel.REAL, "spk_te_1", "test"),
            ("te_1", 910.0, ForensicLabel.FAKE, "spk_te_2", "test"),
        ]
        for sid, freq, lbl, spk, split in specs:
            p = os.path.join(td, f"{sid}.wav")
            _write_wav(p, freq=freq)
            sha = AudioPreprocessor.compute_sha256(p)
            manifest.add_sample(ForensicSample(
                sample_id=sid, file_path=p, sha256=sha,
                modality=ModalityType.AUDIO, label=lbl,
                manipulation_method="Synthetic", source_dataset="UnitTest",
                subject_id=spk, split=split
            ))

        m_path = os.path.join(td, "manifest.json")
        manifest.export_json(m_path)
        yield td, m_path


def test_train_validate_only_and_resume_cli(synthetic_audio_manifest):
    td, m_path = synthetic_audio_manifest
    ckpt_dir = os.path.join(td, "audio_ckpts")

    # 1. --validate-only
    val_proc = subprocess.run(
        [
            sys.executable, "scripts/train_audio_classifier.py",
            "--manifest", m_path,
            "--config", "experiments/configs/audio_cnn.yaml",
            "--validate-only"
        ],
        cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert val_proc.returncode == 0, val_proc.stderr
    assert json.loads(val_proc.stdout)["valid"] is True

    # 2. Train for 2 epochs
    tr_proc = subprocess.run(
        [
            sys.executable, "scripts/train_audio_classifier.py",
            "--manifest", m_path,
            "--config", "experiments/configs/audio_cnn.yaml",
            "--output", ckpt_dir,
            "--epochs", "2",
            "--batch-size", "2",
            "--device", "cpu"
        ],
        cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert tr_proc.returncode == 0, tr_proc.stderr
    assert os.path.exists(os.path.join(ckpt_dir, "best.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "latest.pt"))

    with open(os.path.join(ckpt_dir, "history.json"), "r", encoding="utf-8") as f:
        hist_2 = json.load(f)
    assert len(hist_2) == 2

    # 3. Resume to epoch 3
    res_proc = subprocess.run(
        [
            sys.executable, "scripts/train_audio_classifier.py",
            "--manifest", m_path,
            "--config", "experiments/configs/audio_cnn.yaml",
            "--output", ckpt_dir,
            "--epochs", "3",
            "--batch-size", "2",
            "--device", "cpu",
            "--resume"
        ],
        cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert res_proc.returncode == 0, res_proc.stderr
    with open(os.path.join(ckpt_dir, "history.json"), "r", encoding="utf-8") as f:
        hist_3 = json.load(f)
    assert len(hist_3) == 3
    assert hist_3[-1]["epoch"] == 3
