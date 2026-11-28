"""
TRUTHNET Phase 3 — Integration Tests
Exercises the full FacialForensicAnalyzer pipeline and CLI end-to-end on CPU
using a test Phase 2 checkpoint without modifying Phase 2 baseline code.
"""

import os
import json
import subprocess
import sys
import tempfile
import numpy as np
import torch
import cv2
from PIL import Image
import pytest

from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier
from ml.training.checkpoint_manager import CheckpointManager
from ml.facial_forensics.pipeline import FacialForensicAnalyzer


@pytest.fixture
def phase3_fixture():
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

        img_path = os.path.join(td, "test_face.jpg")
        arr = np.full((256, 256, 3), 80, dtype=np.uint8)
        cv2.ellipse(arr, (128, 128), (60, 80), 0, 0, 360, (200, 175, 160), -1)
        Image.fromarray(arr).save(img_path, format="JPEG")

        yield td, saved["best"], img_path


def test_full_phase3_pipeline_and_artifacts(phase3_fixture):
    td, ckpt_path, img_path = phase3_fixture
    out_dir = os.path.join(td, "output")

    analyzer = FacialForensicAnalyzer(checkpoint_path=ckpt_path, device="cpu")
    report = analyzer.analyze(
        image_path=img_path,
        output_dir=out_dir,
        target_class="fake",
        generate_visualizations=True,
        pretty_json=True
    )

    assert report["schema_version"] == "1.0"
    assert report["project"] == "TRUTHNET"
    assert report["phase"] == 3
    assert len(report["input"]["image_sha256"]) == 64
    assert report["classifier_output"]["model"] == "EfficientNet-B0"
    assert report["classifier_output"]["predicted_class"] in ("REAL", "FAKE")
    assert report["grad_cam_summary"]["status"] == "success"
    assert report["grad_cam_summary"]["target_class"] == "FAKE"
    assert report["artifact_metrics"]["status"] == "exploratory_indicator"
    assert os.path.exists(report["report_path"])

    # Verify JSON is strictly valid
    with open(report["report_path"], "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["analysis_id"] == report["analysis_id"]
    assert len(report["visualizations"]) >= 4


def test_phase3_pipeline_partial_disable_flags(phase3_fixture):
    td, ckpt_path, img_path = phase3_fixture
    analyzer = FacialForensicAnalyzer(checkpoint_path=ckpt_path, device="cpu")

    report = analyzer.analyze(
        image_path=img_path,
        output_dir=None,
        enable_gradcam=False,
        enable_artifacts=False,
        generate_visualizations=False
    )

    assert report["grad_cam_summary"]["status"] == "disabled"
    assert report["artifact_metrics"]["status"] == "disabled"
    assert report["visualizations"] == []


def test_phase3_cli_execution(phase3_fixture):
    td, ckpt_path, img_path = phase3_fixture
    out_dir = os.path.join(td, "cli_out")

    proc = subprocess.run(
        [
            sys.executable, "-m", "ml.facial_forensics.analyze_face",
            "--checkpoint", ckpt_path,
            "--image", img_path,
            "--output-dir", out_dir,
            "--device", "cpu",
            "--pretty-json"
        ],
        cwd=r"D:\WORKSPACE\AI-ML\TRUTHNET",
        capture_output=True,
        text=True
    )
    assert proc.returncode == 0, f"CLI stderr: {proc.stderr}"
    assert "TRUTHNET PHASE 3" in proc.stdout
    assert os.path.exists(os.path.join(out_dir, "report.json"))
