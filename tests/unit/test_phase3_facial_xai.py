"""
TRUTHNET Phase 3 Unit & Integration Tests
Tests facial landmarks, exploratory boundary/FFT/texture metrics,
Grad-CAM hook lifecycle, regional attribution, and full Phase 3 pipeline.

Note: Synthetic images test implementation behavior only, never real-world detection accuracy.
"""

import os
import tempfile
import numpy as np
import torch
import cv2
from PIL import Image
import pytest

from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier
from ml.training.checkpoint_manager import CheckpointManager
from ml.facial_forensics.landmarks import FacialLandmarkExtractor
from ml.facial_forensics.artifact_analyzer import FacialArtifactAnalyzer
from ml.explainability.grad_cam import GradCAM
from ml.facial_forensics.pipeline import FacialForensicsPipeline


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def test_gradcam_shape_range_and_hook_cleanup(temp_dir):
    model = EfficientNetB0Classifier(num_classes=2, pretrained=False)
    grad_cam = GradCAM(model=model)
    target_layer = grad_cam.target_layer

    x = torch.randn(1, 3, 224, 224)

    # Run twice to ensure hooks are cleanly removed every time
    for _ in range(2):
        heatmap, target_cls, logits = grad_cam.generate_heatmap(x, target_class=1, output_size=(224, 224))
        assert heatmap.shape == (224, 224)
        assert float(heatmap.min()) >= 0.0
        assert float(heatmap.max()) <= 1.0 + 1e-6
        assert target_cls == 1
        assert len(logits) == 2

        # Verify no lingering PyTorch hooks remain on target_layer
        assert len(target_layer._forward_hooks) == 0
        assert len(target_layer._backward_hooks) == 0
        assert len(target_layer._backward_pre_hooks) == 0


def test_landmark_extractor_no_face_fallback():
    extractor = FacialLandmarkExtractor(target_size=(224, 224))
    blank_img = np.full((300, 300, 3), 128, dtype=np.uint8)

    det = extractor.detect_faces_and_eyes(blank_img)
    assert det["faces_detected"] == 0
    assert det["primary_face"] is None

    aligned, face_found = extractor.align_and_crop_face(blank_img, det)
    assert aligned.shape == (224, 224, 3)
    assert face_found is False

    regions = extractor.get_anatomical_regions(face_found=False)
    assert "center_subject" in regions


def test_exploratory_artifact_analyzer_boundary_and_fft():
    analyzer = FacialArtifactAnalyzer()
    extractor = FacialLandmarkExtractor(target_size=(224, 224))
    regions = extractor.get_anatomical_regions(face_found=True)

    # 1. Uniform image
    uniform_img = np.full((224, 224, 3), 120, dtype=np.uint8)
    uniform_res = analyzer.analyze(uniform_img, regions)
    assert uniform_res["status"] == "exploratory_indicator"
    assert uniform_res["boundary_lab_color_delta"] == 0.0

    # 2. Synthetic blended seam image (bright inner oval on dark background)
    seam_img = np.full((224, 224, 3), 30, dtype=np.uint8)
    cv2.ellipse(seam_img, (112, 112), (62, 76), 0, 0, 360, (210, 180, 170), -1)
    seam_res = analyzer.analyze(seam_img, regions)

    assert seam_res["boundary_lab_color_delta"] > uniform_res["boundary_lab_color_delta"]
    assert 0.0 <= seam_res["high_frequency_energy_ratio"] <= 1.0
    assert "region_laplacian_variance" in seam_res


def test_gradcam_region_attribution():
    extractor = FacialLandmarkExtractor(target_size=(224, 224))
    regions = extractor.get_anatomical_regions(face_found=True)

    # Create synthetic heatmap with peak in mouth region
    heatmap = np.zeros((224, 224), dtype=np.float32)
    x1, y1, x2, y2 = regions["mouth"]
    heatmap[y1:y2, x1:x2] = 0.95

    attr = GradCAM.attribute_regions(heatmap, regions)
    top_region = next(iter(attr.keys()))
    assert top_region == "mouth"
    assert attr["mouth"]["mean_activation"] >= 0.9


def test_phase3_pipeline_integration_with_phase2_checkpoint(temp_dir):
    # 1. Create a Phase 2 checkpoint without touching Phase 2 code
    ckpt_dir = os.path.join(temp_dir, "ckpts")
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

    # 2. Save a synthetic image
    img_path = os.path.join(temp_dir, "synthetic_subject.jpg")
    img_arr = np.full((256, 256, 3), 100, dtype=np.uint8)
    cv2.ellipse(img_arr, (128, 128), (60, 80), 0, 0, 360, (200, 170, 150), -1)
    Image.fromarray(img_arr).save(img_path, format="JPEG")

    # 3. Run Phase 3 pipeline
    out_dir = os.path.join(temp_dir, "xai_out")
    pipeline = FacialForensicsPipeline(checkpoint_path=saved["best"], device="cpu")
    report = pipeline.analyze(image_path=img_path, output_dir=out_dir, target_class=1)

    # 4. Validate structured forensic output
    assert len(report["image_sha256"]) == 64
    assert report["classifier_output"]["predicted_class"] in ("REAL", "FAKE")
    assert report["grad_cam_attention"]["target_class_explained"] == "FAKE"
    assert os.path.exists(report["grad_cam_attention"]["heatmap_overlay_path"])
    assert os.path.exists(report["grad_cam_attention"]["landmarks_overlay_path"])
    assert report["exploratory_artifact_indicators"]["status"] == "exploratory_indicator"
    assert "attention_vs_evidence" in report["forensic_notes"]
