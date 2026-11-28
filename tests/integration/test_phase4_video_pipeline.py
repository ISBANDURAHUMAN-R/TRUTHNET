"""
TRUTHNET Phase 4 — End-to-End Video Forensics Integration Tests
Tests the complete VideoForensicAnalyzer pipeline and scripts/analyze_video.py CLI
on CPU using synthetic video fixtures and a Phase 2 test checkpoint.
"""

import os
import json
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch
import cv2
import pytest

from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier
from ml.training.checkpoint_manager import CheckpointManager
from ml.video_forensics.config import VideoForensicsConfig
from ml.video_forensics.pipeline import VideoForensicAnalyzer


@pytest.fixture
def video_pipeline_fixture():
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = os.path.join(td, "ckpts")
        mgr = CheckpointManager(checkpoint_dir=ckpt_dir)
        model = EfficientNetB0Classifier(num_classes=2, pretrained=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        saved = mgr.save_checkpoint(
            epoch=1,
            model=model,
            optimizer=optimizer,
            scheduler=None,
            metrics={"val_loss": 0.69},
            config={"model_name": "efficientnet_b0"}
        )

        vid_path = os.path.join(td, "synthetic_test.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(vid_path, fourcc, 10.0, (160, 120))
        for i in range(25):
            frame = np.full((120, 160, 3), 40 + (i * 5) % 150, dtype=np.uint8)
            cv2.ellipse(frame, (80, 60), (30, 40), 0, 0, 360, (200, 175, 160), -1)
            out.write(frame)
        out.release()

        yield td, saved["best"], vid_path


def test_full_video_pipeline_execution(video_pipeline_fixture):
    td, ckpt_path, vid_path = video_pipeline_fixture
    out_dir = os.path.join(td, "video_out")

    cfg = VideoForensicsConfig(
        sampling_method="uniform",
        sampling_interval_seconds=0.5,
        max_frames=10,
        face_analysis_interval=2,
        enable_gradcam=True,
        generate_visualizations=True,
        device="cpu"
    )
    analyzer = VideoForensicAnalyzer(checkpoint_path=ckpt_path, config=cfg)
    report = analyzer.analyze(video_path=vid_path, output_dir=out_dir, pretty_json=True)

    assert report["schema_version"] == "1.0"
    assert report["analysis_type"] == "video_forensics"
    assert report["phase"] == 4
    assert len(report["video"]["sha256"]) == 64
    assert report["analysis"]["sampled_frame_count"] == 5
    assert report["evidence_summary"]["analyzed_frames_count"] == 5
    assert len(report["integrity"]["report_sha256"]) == 64
    assert os.path.exists(report["report_path"])

    # Verify visualizations generated
    vis_paths = [v["path"] for v in report["visualizations"]]
    assert len(vis_paths) == 3
    for vp in vis_paths:
        assert os.path.exists(vp)

    # Verify JSON loads cleanly
    with open(report["report_path"], "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["analysis_id"] == report["analysis_id"]


def test_video_cli_execution(video_pipeline_fixture):
    td, ckpt_path, vid_path = video_pipeline_fixture
    out_dir = os.path.join(td, "cli_out")

    proc = subprocess.run(
        [
            sys.executable, "scripts/analyze_video.py",
            "--input", vid_path,
            "--checkpoint", ckpt_path,
            "--output", out_dir,
            "--sampling-interval", "1.0",
            "--max-frames", "5",
            "--device", "cpu",
            "--pretty-json"
        ],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True
    )
    assert proc.returncode == 0, f"CLI stderr: {proc.stderr}"
    assert "TRUTHNET PHASE 4" in proc.stdout
    assert os.path.exists(os.path.join(out_dir, "report.json"))
