"""
TRUTHNET Phase 2 Unit and Integration Tests
Tests model architecture, factory registration, transforms, metrics,
training loop, checkpoint persistence, resumption, and inference service.
"""

import os
import tempfile
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
import pytest

from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier
from ml.image_detection.model_factory import ModelFactory, ModelRegistryError
from ml.datasets.dataset_manifest import DatasetManifest, ForensicSample, ModalityType, ForensicLabel
from ml.datasets.image_dataset import ForensicImageDataset, DatasetIntegrityError
from ml.datasets.transforms import get_training_transforms, get_evaluation_transforms
from ml.evaluation.metrics import compute_forensic_metrics
from ml.training.checkpoint_manager import CheckpointManager, CheckpointError
from ml.training.training_engine import TrainingEngine, TrainingConfig
from ml.inference.predict_image import ImageInferenceService, InferenceServiceError


@pytest.fixture
def temp_env():
    with tempfile.TemporaryDirectory() as td:
        yield td


def create_synthetic_image(path: str, color=(120, 120, 120)):
    img = Image.new("RGB", (100, 100), color=color)
    img.save(path, format="JPEG")
    return path


# ============================================================================
# 1. MODEL ARCHITECTURE & FACTORY TESTS
# ============================================================================

def test_model_architecture_and_forward():
    model = EfficientNetB0Classifier(num_classes=2, dropout_rate=0.2, pretrained=False)
    x = torch.randn(2, 3, 224, 224)

    # Forward must return raw 2-class logits of shape (2, 2)
    logits = model(x)
    assert logits.shape == (2, 2)

    # Probabilities must sum to 1.0 per sample
    probs = model.predict_probabilities(x)
    assert probs.shape == (2, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)


def test_model_freezing_and_fine_tuning():
    model = EfficientNetB0Classifier(num_classes=2, pretrained=False)

    # Freeze entire feature extractor
    model.set_backbone_trainable(False)
    assert all(not p.requires_grad for p in model.backbone.features.parameters())
    assert all(p.requires_grad for p in model.backbone.classifier.parameters())

    # Fine-tune top 2 blocks
    model.fine_tune_top_layers(num_blocks=2)
    # Classifier still trainable
    assert all(p.requires_grad for p in model.backbone.classifier.parameters())
    # Top features trainable
    assert any(p.requires_grad for p in model.backbone.features.parameters())


def test_model_factory():
    available = ModelFactory.list_available_models()
    assert "efficientnet_b0" in available

    model = ModelFactory.create("efficientnet_b0", num_classes=2, pretrained=False)
    assert isinstance(model, EfficientNetB0Classifier)

    with pytest.raises(ModelRegistryError):
        ModelFactory.create("non_existent_model_name")


# ============================================================================
# 2. DATASET & TRANSFORM TESTS
# ============================================================================

def test_transforms_determinism():
    train_t = get_training_transforms(image_size=(224, 224))
    eval_t = get_evaluation_transforms(image_size=(224, 224))

    img = Image.new("RGB", (64, 64), color=(200, 100, 50))
    tensor_eval1 = eval_t(img)
    tensor_eval2 = eval_t(img)

    # Evaluation transforms must be strictly deterministic (identical output)
    assert torch.equal(tensor_eval1, tensor_eval2)
    assert tensor_eval1.shape == (3, 224, 224)


def test_image_dataset_loading_and_errors(temp_env):
    manifest = DatasetManifest(name="TestSet")
    real_img = os.path.join(temp_env, "real.jpg")
    fake_img = os.path.join(temp_env, "fake.jpg")
    create_synthetic_image(real_img, color=(50, 50, 50))
    create_synthetic_image(fake_img, color=(200, 200, 200))

    s1 = ForensicSample("s1", real_img, "h1", ModalityType.IMAGE, ForensicLabel.REAL, "Authentic", "FF", "sub1", "train")
    s2 = ForensicSample("s2", fake_img, "h2", ModalityType.IMAGE, ForensicLabel.FAKE, "Deepfakes", "FF", "sub2", "train")
    manifest.add_sample(s1)
    manifest.add_sample(s2)

    dataset = ForensicImageDataset.from_manifest(manifest, split="train", strict_validation=True)
    assert len(dataset) == 2
    dist = dataset.get_class_distribution()
    assert dist["real"] == 1 and dist["fake"] == 1

    tensor, label, meta = dataset[0]
    assert tensor.shape == (3, 224, 224)
    assert label in (0, 1)

    # Test missing image error
    s_missing = ForensicSample("s_miss", os.path.join(temp_env, "none.jpg"), "h3", ModalityType.IMAGE, ForensicLabel.REAL, "A", "FF", "sub3", "train")
    manifest.add_sample(s_missing)
    with pytest.raises(DatasetIntegrityError):
        ForensicImageDataset.from_manifest(manifest, split="train", strict_validation=True)


# ============================================================================
# 3. METRICS TESTS
# ============================================================================

def test_metrics_calculation_standard():
    y_true = np.array([0, 0, 1, 1])
    y_probs = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.1, 0.9]
    ])
    metrics = compute_forensic_metrics(y_true, y_probs)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 2
    assert metrics["confusion_matrix"]["tn"] == 2


def test_metrics_single_class_safe_handling():
    # Only REAL samples present
    y_true = np.array([0, 0, 0])
    y_probs = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.7, 0.3]
    ])
    metrics = compute_forensic_metrics(y_true, y_probs)
    assert metrics["accuracy"] == 1.0
    # ROC-AUC must be None rather than failing with an unhandled exception
    assert metrics["roc_auc"] is None
    assert "undefined" in metrics["auc_status"].lower()


# ============================================================================
# 4. CHECKPOINT & RESUME TESTS
# ============================================================================

def test_checkpoint_saving_and_restoration(temp_env):
    ckpt_dir = os.path.join(temp_env, "ckpts")
    mgr = CheckpointManager(checkpoint_dir=ckpt_dir, metric_name="val_loss", mode="min")

    model = EfficientNetB0Classifier(num_classes=2, pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Save epoch 1
    metrics_ep1 = {"val_loss": 0.45, "val_accuracy": 0.85}
    saved_ep1 = mgr.save_checkpoint(
        epoch=1,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        metrics=metrics_ep1,
        config={"model": "efficientnet_b0"}
    )
    assert os.path.exists(saved_ep1["latest"])
    assert os.path.exists(saved_ep1["best"])
    assert mgr.best_metric == 0.45

    # Save epoch 2 with worse loss (should update latest, NOT best)
    metrics_ep2 = {"val_loss": 0.55, "val_accuracy": 0.80}
    saved_ep2 = mgr.save_checkpoint(
        epoch=2,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        metrics=metrics_ep2,
        config={"model": "efficientnet_b0"}
    )
    assert "best" not in saved_ep2
    assert mgr.best_metric == 0.45

    # Test loading checkpoint
    new_model = EfficientNetB0Classifier(num_classes=2, pretrained=False)
    new_opt = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
    res = mgr.load_checkpoint(saved_ep1["latest"], new_model, new_opt)

    assert res["epoch"] == 2
    assert res["best_metric"] == 0.45


# ============================================================================
# 5. FULL TRAINING ENGINE & INFERENCE INTEGRATION TEST
# ============================================================================

def test_full_training_and_inference_integration(temp_env):
    # 1. Create synthetic dataset with 4 train and 2 val images
    data_dir = os.path.join(temp_env, "data")
    os.makedirs(data_dir, exist_ok=True)
    manifest = DatasetManifest(name="IntegrationManifest")

    for i in range(4):
        p = os.path.join(data_dir, f"train_{i}.jpg")
        create_synthetic_image(p)
        lbl = ForensicLabel.REAL if i % 2 == 0 else ForensicLabel.FAKE
        manifest.add_sample(ForensicSample(f"tr_{i}", p, f"h_tr_{i}", ModalityType.IMAGE, lbl, "A", "FF", f"sub_tr_{i}", "train"))

    for i in range(2):
        p = os.path.join(data_dir, f"val_{i}.jpg")
        create_synthetic_image(p)
        lbl = ForensicLabel.REAL if i == 0 else ForensicLabel.FAKE
        manifest.add_sample(ForensicSample(f"val_{i}", p, f"h_val_{i}", ModalityType.IMAGE, lbl, "A", "FF", f"sub_val_{i}", "val"))

    train_ds = ForensicImageDataset.from_manifest(manifest, split="train")
    val_ds = ForensicImageDataset.from_manifest(manifest, split="val")

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    # 2. Setup training config for 2 fast epochs
    ckpt_dir = os.path.join(temp_env, "model_ckpts")
    cfg = TrainingConfig(
        model_name="efficientnet_b0",
        image_size=224,
        batch_size=2,
        epochs=2,
        early_stopping_patience=2,
        checkpoint_dir=ckpt_dir,
        device="cpu"
    )

    model = EfficientNetB0Classifier(num_classes=2, pretrained=False)
    engine = TrainingEngine(model=model, config=cfg)

    # 3. Fit
    results = engine.fit(train_loader=train_loader, val_loader=val_loader)
    assert results["total_epochs"] == 2
    assert os.path.exists(os.path.join(ckpt_dir, "best.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "latest.pt"))

    # 4. Run inference service using best.pt on a test image
    test_img = os.path.join(data_dir, "test_sample.jpg")
    create_synthetic_image(test_img)

    service = ImageInferenceService(checkpoint_path=os.path.join(ckpt_dir, "best.pt"), device="cpu")
    pred = service.predict_image(test_img)

    assert pred["predicted_class"] in ("REAL", "FAKE")
    assert "probabilities" in pred
    assert 0.0 <= pred["probabilities"]["real"] <= 1.0
    assert 0.0 <= pred["probabilities"]["fake"] <= 1.0
    assert len(pred["raw_logits"]) == 2
    assert pred["inference_duration_ms"] > 0
