"""
TRUTHNET Phase 5 — End-to-End Audio Forensics Integration Tests
Exercises AudioForensicAnalyzer and scripts/analyze_audio.py on CPU
using synthetic WAV fixtures. Verifies honest untrained-model behavior,
JSON schema, integrity hash, and PNG visualization outputs.
"""

import os
import json
import sys
import wave
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
import pytest

from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.pipeline import AudioForensicAnalyzer
from ml.audio_forensics.audio_classifier import LogMelAudioCNN


@pytest.fixture
def audio_fixture():
    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "synthetic_speech.wav")
        sr = 16000
        dur = 4.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = 0.4 * np.sin(2.0 * np.pi * 300.0 * t) + 0.15 * np.sin(2.0 * np.pi * 900.0 * t)
        pcm = (sig * 32767).astype(np.int16).tobytes()
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm)

        # Test double checkpoint (for testing trained-path serialization only)
        model = LogMelAudioCNN()
        ckpt_path = os.path.join(td, "test_audio_double.pt")
        torch.save({
            "trained": True,
            "model_architecture": model.get_config(),
            "model_state_dict": model.state_dict()
        }, ckpt_path)

        yield td, wav_path, ckpt_path


def test_audio_pipeline_without_checkpoint(audio_fixture):
    td, wav_path, _ = audio_fixture
    out_dir = os.path.join(td, "out_no_ckpt")

    cfg = AudioForensicsConfig(segment_duration_seconds=2.0, generate_visualizations=True)
    analyzer = AudioForensicAnalyzer(checkpoint_path=None, config=cfg)
    report = analyzer.analyze(wav_path, output_dir=out_dir, pretty_json=True)

    assert report["schema_version"] == "1.0"
    assert report["analysis_type"] == "audio_forensics"
    assert report["phase"] == 5
    assert report["analysis"]["segment_count"] == 2
    assert report["analysis"]["analyzed_segment_count"] == 2
    assert report["evidence_summary"]["model_prediction_summary"]["model_predictions_available"] is False
    assert len(report["integrity"]["report_sha256"]) == 64
    assert os.path.exists(report["report_path"])
    assert len(report["visualizations"]) == 3
    for v in report["visualizations"]:
        assert os.path.exists(v["path"])


def test_audio_pipeline_with_test_checkpoint_and_cli(audio_fixture):
    td, wav_path, ckpt_path = audio_fixture
    out_dir = os.path.join(td, "out_cli")

    proc = subprocess.run(
        [
            sys.executable, "scripts/analyze_audio.py",
            "--input", wav_path,
            "--output", out_dir,
            "--checkpoint", ckpt_path,
            "--segment-duration", "2.0",
            "--device", "cpu",
            "--pretty-json"
        ],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True
    )
    assert proc.returncode == 0, f"CLI stderr: {proc.stderr}"
    assert "TRUTHNET PHASE 5" in proc.stdout

    with open(os.path.join(out_dir, "report.json"), "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["evidence_summary"]["model_prediction_summary"]["model_predictions_available"] is True
    assert loaded["evidence_summary"]["model_prediction_summary"]["usable_predictions_count"] == 2
