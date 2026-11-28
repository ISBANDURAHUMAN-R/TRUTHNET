"""
TRUTHNET Phase 5B — Integration Tests for Audio Evaluation Pipeline & CLI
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
from ml.audio_forensics.audio_evaluator import AudioEvaluator, AudioEvaluationError


REPO_ROOT = str(Path(__file__).resolve().parents[2])


def _write_wav(path: str, freq: float, sr: int = 16000, dur: float = 1.0):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    pcm = (0.4 * np.sin(2.0 * np.pi * freq * t) * 32767).astype(np.int16).tobytes()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def test_audio_evaluation_pipeline_and_cli():
    with tempfile.TemporaryDirectory() as td:
        manifest = DatasetManifest(name="EvalPipelineTest")
        specs = [
            ("tr_0", 220.0, ForensicLabel.REAL, "spk_tr_1", "train"),
            ("tr_1", 880.0, ForensicLabel.FAKE, "spk_tr_2", "train"),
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
        ckpt_dir = os.path.join(td, "ckpts")
        eval_dir = os.path.join(td, "eval_out")

        # 1. Train tiny synthetic model for 1 epoch
        tr_proc = subprocess.run(
            [
                sys.executable, "scripts/train_audio_classifier.py",
                "--manifest", m_path,
                "--config", "experiments/configs/audio_cnn.yaml",
                "--output", ckpt_dir,
                "--epochs", "1",
                "--batch-size", "2",
                "--device", "cpu"
            ],
            cwd=REPO_ROOT, capture_output=True, text=True
        )
        assert tr_proc.returncode == 0, tr_proc.stderr

        best_ckpt = os.path.join(ckpt_dir, "best.pt")

        # 2. Prevent accidental evaluation on train split
        ev = AudioEvaluator(checkpoint_path=best_ckpt, device="cpu")
        with pytest.raises(AudioEvaluationError):
            ev.evaluate(m_path, split="train")

        # 3. Run evaluate_audio_classifier.py CLI on test split
        ev_proc = subprocess.run(
            [
                sys.executable, "scripts/evaluate_audio_classifier.py",
                "--checkpoint", best_ckpt,
                "--manifest", m_path,
                "--split", "test",
                "--device", "cpu",
                "--output", eval_dir,
                "--pretty-json"
            ],
            cwd=REPO_ROOT, capture_output=True, text=True
        )
        assert ev_proc.returncode == 0, ev_proc.stderr
        assert "TRUTHNET PHASE 5B" in ev_proc.stdout

        for fname in ["metrics.json", "predictions.csv", "confusion_matrix.json", "evaluation_summary.json", "roc_curve.png", "precision_recall_curve.png"]:
            assert os.path.exists(os.path.join(eval_dir, fname)), f"Missing {fname}"
