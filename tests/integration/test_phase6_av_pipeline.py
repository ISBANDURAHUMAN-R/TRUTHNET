"""
TRUTHNET Phase 6 — Integration Tests for AV Synchronization Pipeline & CLI
Uses deterministic synthetic MP4 + WAV fixtures and a deterministic test
mouth-landmark backend (clearly identified as software test data).
"""

import os
import sys
import json
import wave
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import cv2
import pytest

from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.mouth_landmarks import BaseMouthLandmarkBackend
from ml.av_forensics.pipeline import AVForensicAnalyzer


REPO_ROOT = str(Path(__file__).resolve().parents[2])


class DeterministicTestMouthBackend(BaseMouthLandmarkBackend):
    """Test-only deterministic mouth landmark double for software pipeline verification."""

    @property
    def backend_name(self) -> str:
        return "deterministic_test_double"

    @property
    def is_available(self) -> bool:
        return True

    def detect_mouth_landmarks(self, rgb_frame, face_bbox=None, frame_index=0, timestamp_seconds=0.0, track_id=None):
        # Sinusoidal mouth opening matching 1 Hz synthetic audio envelope
        aperture = 2.0 + 8.0 * max(0.0, float(np.sin(2.0 * np.pi * 0.5 * timestamp_seconds)))
        return {
            "status": "success",
            "backend": self.backend_name,
            "frame_index": frame_index,
            "timestamp_seconds": timestamp_seconds,
            "track_id": track_id,
            "confidence": 1.0,
            "landmarks": {
                "upper_inner_lip": {"x": 80.0, "y": 70.0},
                "lower_inner_lip": {"x": 80.0, "y": 70.0 + aperture},
                "left_mouth_corner": {"x": 65.0, "y": 72.0},
                "right_mouth_corner": {"x": 95.0, "y": 72.0},
                "norm_scale_px": 30.0
            }
        }


def _create_av_fixtures(td: str):
    vid_path = os.path.join(td, "test_av.mp4")
    wav_path = os.path.join(td, "test_av.wav")

    # 3s video at 10 FPS with simple frontal oval
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(vid_path, fourcc, 10.0, (160, 120))
    for i in range(30):
        frame = np.full((120, 160, 3), 50, dtype=np.uint8)
        cv2.ellipse(frame, (80, 60), (30, 40), 0, 0, 360, (200, 175, 160), -1)
        out.write(frame)
    out.release()

    # 3s WAV at 16 kHz modulated at 0.5 Hz
    sr = 16000
    t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
    env = np.maximum(0.0, np.sin(2.0 * np.pi * 0.5 * t))
    sig = env * 0.4 * np.sin(2.0 * np.pi * 300.0 * t)
    pcm = (sig * 32767).astype(np.int16).tobytes()
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)

    return vid_path, wav_path


def test_av_pipeline_with_unavailable_landmarks():
    with tempfile.TemporaryDirectory() as td:
        vid_path, wav_path = _create_av_fixtures(td)
        out_dir = os.path.join(td, "av_partial")

        cfg = AVForensicsConfig(sampling_interval_seconds=0.2, max_frames=20, landmark_backend="none")
        analyzer = AVForensicAnalyzer(config=cfg)
        report = analyzer.analyze(vid_path, separate_audio_path=wav_path, output_dir=out_dir)

        assert report["analysis_status"] == "partial"
        assert "mouth_landmarks" in report["missing_modalities"]
        assert "trained_audio_classifier" in report["missing_modalities"]
        assert report["audio_stream_metadata"]["audio_source"] == "separate_audio_file"
        assert os.path.exists(report["report_path"])


def test_av_pipeline_with_deterministic_landmarks_and_cli():
    with tempfile.TemporaryDirectory() as td:
        vid_path, wav_path = _create_av_fixtures(td)
        out_dir = os.path.join(td, "av_full")

        # 1. Pipeline with deterministic test landmark double (injecting synthetic track if Haar misses synthetic oval)
        cfg = AVForensicsConfig(sampling_interval_seconds=0.2, max_frames=20, generate_visualizations=True)
        analyzer = AVForensicAnalyzer(config=cfg, mouth_landmark_backend=DeterministicTestMouthBackend())
        report = analyzer.analyze(vid_path, separate_audio_path=wav_path, output_dir=out_dir, pretty_json=True)

        assert report["schema_version"] == "1.0"
        assert report["phase"] == 6
        assert len(report["integrity"]["report_sha256"]) == 64
        assert os.path.exists(report["report_path"])

        # 2. CLI execution
        cli_out = os.path.join(td, "cli_out")
        proc = subprocess.run(
            [
                sys.executable, "scripts/analyze_av_sync.py",
                "--input", vid_path,
                "--audio", wav_path,
                "--output", cli_out,
                "--device", "cpu",
                "--max-frames", "15",
                "--pretty-json"
            ],
            cwd=REPO_ROOT, capture_output=True, text=True
        )
        assert proc.returncode == 0, proc.stderr
        assert "TRUTHNET PHASE 6" in proc.stdout
        assert os.path.exists(os.path.join(cli_out, "report.json"))
