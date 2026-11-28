"""
TRUTHNET Phase 3 — Comprehensive Unit Tests
Covers face detection, landmarks, alignment, regions, quality assessment,
boundary analysis, frequency analysis, texture analysis, Grad-CAM hook lifecycle,
region attribution, and structured JSON report serialization.

Synthetic images test implementation behavior only; they do not establish
real-world deepfake detection accuracy.
"""

import json
import math
import numpy as np
import torch
import cv2
import pytest

from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier
from ml.explainability.grad_cam import GradCAM
from ml.facial_forensics.face_detector import HaarFaceDetector, create_face_detector
from ml.facial_forensics.landmarks import FacialLandmarkExtractor
from ml.facial_forensics.face_alignment import FaceAligner
from ml.facial_forensics.face_regions import FaceRegionExtractor
from ml.facial_forensics.face_quality import FaceQualityAssessor
from ml.facial_forensics.boundary_analysis import BoundaryAnalyzer
from ml.facial_forensics.frequency_analysis import FrequencyAnalyzer
from ml.facial_forensics.texture_analysis import TextureAnalyzer
from ml.facial_forensics.region_attribution import RegionAttributionMapper
from ml.facial_forensics.report_generator import ForensicReportGenerator, sanitize_for_json


def test_face_detector_no_face_and_invalid_input():
    detector = create_face_detector(prefer_mediapipe=False)
    assert isinstance(detector, HaarFaceDetector)

    blank = np.full((200, 200, 3), 128, dtype=np.uint8)
    res = detector.detect(blank)
    assert res["status"] == "no_face_detected"
    assert res["faces"] == []

    bad = np.zeros((200, 200), dtype=np.uint8)
    err_res = detector.detect(bad)
    assert err_res["status"] == "error"


def test_landmarks_and_missing_fallback():
    extractor = FacialLandmarkExtractor()
    blank = np.full((256, 256, 3), 120, dtype=np.uint8)
    bbox = {"x": 40, "y": 40, "width": 160, "height": 160}

    res = extractor.extract(blank, bbox)
    assert res["status"] == "partial"
    assert "left_eye" in res["unavailable_landmarks"]
    assert res["geometry"]["face_aspect_ratio"] == 1.0
    assert 0.0 <= res["completeness"] <= 1.0

    bad_res = extractor.extract(blank, {"x": 0, "y": 0, "width": 0, "height": 0})
    assert bad_res["status"] == "error"


def test_face_alignment_rotation_and_fallback():
    aligner = FaceAligner(output_size=(224, 224))
    img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)

    # Fallback when no face
    res_none = aligner.align(img, None, None)
    assert res_none["status"] == "fallback_full_image"
    assert res_none["aligned_image"].shape == (224, 224, 3)
    assert res_none["rotation_applied"] is False

    # Rotation applied when eye centers have >1 deg tilt
    lm = {
        "geometry": {
            "left_eye_center": (110, 110),
            "right_eye_center": (190, 125)
        }
    }
    res_rot = aligner.align(img, {"x": 80, "y": 80, "width": 140, "height": 140}, lm)
    assert res_rot["status"] == "aligned"
    assert res_rot["rotation_applied"] is True
    assert res_rot["affine_matrix"] is not None
    assert res_rot["aligned_image"].shape == (224, 224, 3)


def test_face_regions_extraction_and_unavailable():
    extractor = FaceRegionExtractor()
    aligned = np.zeros((224, 224, 3), dtype=np.uint8)

    res_ok = extractor.extract_regions(aligned, face_detected=True)
    assert res_ok["status"] == "success"
    for expected in ["left_eye", "right_eye", "nose", "mouth", "forehead", "left_cheek", "right_cheek", "jawline", "face_boundary"]:
        assert expected in res_ok["regions"]
        x1, y1, x2, y2 = res_ok["regions"][expected]["bbox"]
        assert 0 <= x1 < x2 <= 224
        assert 0 <= y1 < y2 <= 224

    res_no_face = extractor.extract_regions(aligned, face_detected=False)
    assert res_no_face["status"] == "unavailable"
    assert res_no_face["regions"] == {}


def test_face_quality_assessor():
    assessor = FaceQualityAssessor()
    blank = np.full((256, 256, 3), 120, dtype=np.uint8)

    q_none = assessor.assess(blank, None, 0.0)
    assert q_none["status"] == "no_face_detected"

    q_small = assessor.assess(blank, {"x": 10, "y": 10, "width": 20, "height": 20}, 0.0)
    assert q_small["status"] == "insufficient_quality"

    q_blur = assessor.assess(blank, {"x": 20, "y": 20, "width": 120, "height": 120}, 0.0)
    assert q_blur["status"] == "limited_quality"


def test_boundary_analyzer_uniform_vs_seam():
    analyzer = BoundaryAnalyzer()

    uniform = np.full((224, 224, 3), 128, dtype=np.uint8)
    u_res = analyzer.analyze(uniform)
    assert u_res["status"] == "success"
    assert u_res["color_consistency"]["mean_lab_distance"] == 0.0
    assert u_res["gradient_analysis"]["boundary_gradient_ratio"] == 0.0

    seam = np.full((224, 224, 3), 25, dtype=np.uint8)
    cv2.ellipse(seam, (112, 112), (62, 76), 0, 0, 360, (215, 185, 175), -1)
    s_res = analyzer.analyze(seam)
    assert s_res["status"] == "success"
    assert s_res["color_consistency"]["mean_lab_distance"] > 0.0
    assert s_res["gradient_analysis"]["boundary_gradient_ratio"] > 0.0


def test_frequency_analyzer_flat_and_high_freq_pattern():
    analyzer = FrequencyAnalyzer(high_freq_radius_ratio=0.5)

    flat = np.full((224, 224, 3), 100, dtype=np.uint8)
    flat_res = analyzer.analyze(flat)
    assert flat_res["status"] == "success"
    assert math.isfinite(flat_res["fft"]["high_frequency_energy_ratio"])

    # Checkerboard high-frequency synthetic pattern
    yy, xx = np.indices((224, 224))
    checker = (((xx + yy) % 2) * 255).astype(np.uint8)
    checker_rgb = np.stack([checker, checker, checker], axis=-1)
    chk_res = analyzer.analyze(checker_rgb)
    assert chk_res["fft"]["high_frequency_energy_ratio"] > flat_res["fft"]["high_frequency_energy_ratio"]


def test_texture_analyzer_disparity_and_flat():
    analyzer = TextureAnalyzer()
    regions = {
        "left_eye": {"bbox": (20, 20, 80, 80)},
        "mouth": {"bbox": (60, 140, 160, 190)}
    }

    flat = np.full((224, 224, 3), 120, dtype=np.uint8)
    f_res = analyzer.analyze(flat, regions)
    assert f_res["status"] == "success"
    assert f_res["texture_variance_disparity"] == 0.0

    # Add noise only in left_eye
    textured = flat.copy()
    textured[20:80, 20:80] = np.random.randint(0, 255, (60, 60, 3), dtype=np.uint8)
    t_res = analyzer.analyze(textured, regions)
    assert t_res["texture_variance_disparity"] > 0.0


def test_gradcam_hooks_cleanup_and_model_preservation():
    model = EfficientNetB0Classifier(num_classes=2, pretrained=False)
    # Snapshot initial weights to prove Phase 2 parameters remain untouched
    initial_param = model.backbone.classifier[1].weight.clone().detach()

    grad_cam = GradCAM(model=model)
    target_layer = grad_cam.target_layer
    x = torch.randn(1, 3, 224, 224)

    for tc in (0, 1):
        res = grad_cam.explain(x, target_class=tc, output_size=(224, 224))
        assert res["status"] == "success"
        assert res["heatmap"].shape == (224, 224)
        assert float(res["heatmap"].min()) >= 0.0
        assert float(res["heatmap"].max()) <= 1.0
        assert res["target_class_id"] == tc
        assert len(target_layer._forward_hooks) == 0
        assert len(target_layer._backward_hooks) == 0
        assert len(target_layer._backward_pre_hooks) == 0

    # Exception safety: invalid target_class must still clean up hooks
    with pytest.raises(ValueError):
        grad_cam.explain(x, target_class=99)
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0

    # Weights unchanged
    assert torch.equal(initial_param, model.backbone.classifier[1].weight)


def test_region_attribution_ranking_and_label():
    mapper = RegionAttributionMapper()
    reg_res = {
        "regions": {
            "left_eye": {"bbox": (40, 50, 90, 90)},
            "mouth": {"bbox": (65, 140, 155, 190)}
        },
        "unavailable_regions": []
    }
    heatmap = np.zeros((224, 224), dtype=np.float32)
    heatmap[140:190, 65:155] = 0.85

    attr = mapper.map_attributions(heatmap, reg_res)
    assert attr["status"] == "success"
    ranked = attr["ranked_attention_regions"]
    assert ranked[0]["model_attention_region"] == "mouth"
    assert ranked[0]["mean_activation"] == pytest.approx(0.85, abs=1e-4)


def test_report_nan_sanitization():
    dirty = {"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")]}
    clean = sanitize_for_json(dirty)
    assert clean == {"a": None, "b": None, "c": [1.0, None]}
    dumped = json.dumps(clean, allow_nan=False)
    assert "null" in dumped
