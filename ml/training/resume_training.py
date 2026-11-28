"""
TRUTHNET Resume Training CLI
Restores model weights, optimizer state, scheduler state, and random generators
to seamlessly continue interrupted training runs.

Usage:
  python -m ml.training.resume_training --checkpoint ml/checkpoints/image_classifier/efficientnet_b0/latest.pt
"""

import os
import sys
import argparse
import logging
import torch
from torch.utils.data import DataLoader

from ml.image_detection.model_factory import ModelFactory
from ml.datasets.image_dataset import ForensicImageDataset
from ml.training.training_engine import TrainingEngine, TrainingConfig
from ml.training.checkpoint_manager import CheckpointManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("resume_training")

def resume_training(checkpoint_path: str, manifest_path: str = None, total_epochs: int = None):
    if not os.path.exists(checkpoint_path):
        logger.error(f"Target checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    logger.info(f"Loading checkpoint metadata from: {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_cfg = ckpt.get("config", {})
    arch_cfg = ckpt.get("model_architecture", {})

    manifest_to_use = manifest_path or saved_cfg.get("manifest_path", "data/manifests/benchmark_manifest.json")
    if not os.path.exists(manifest_to_use):
        logger.error(f"Dataset manifest not found at: {manifest_to_use}")
        sys.exit(1)

    # 1. Build Model
    model_name = arch_cfg.get("model_name", "efficientnet_b0")
    model = ModelFactory.create(
        model_name=model_name,
        num_classes=arch_cfg.get("num_classes", 2),
        dropout_rate=arch_cfg.get("dropout_rate", 0.3),
        pretrained=False
    )

    # 2. Reconstruct Training Config
    epochs = total_epochs or saved_cfg.get("epochs", 20)
    train_config = TrainingConfig(
        model_name=model_name,
        image_size=saved_cfg.get("image_size", 224),
        batch_size=saved_cfg.get("batch_size", 16),
        epochs=epochs,
        optimizer=saved_cfg.get("optimizer", "AdamW"),
        learning_rate=float(saved_cfg.get("learning_rate", 0.0001)),
        weight_decay=float(saved_cfg.get("weight_decay", 0.0001)),
        scheduler=saved_cfg.get("scheduler", "ReduceLROnPlateau"),
        scheduler_factor=float(saved_cfg.get("scheduler_factor", 0.5)),
        scheduler_patience=int(saved_cfg.get("scheduler_patience", 2)),
        early_stopping_patience=int(saved_cfg.get("early_stopping_patience", 5)),
        early_stopping_metric=saved_cfg.get("early_stopping_metric", "val_loss"),
        early_stopping_mode=saved_cfg.get("early_stopping_mode", "min"),
        gradient_clipping=float(saved_cfg.get("gradient_clipping", 1.0)),
        mixed_precision=bool(saved_cfg.get("mixed_precision", False)),
        device=saved_cfg.get("device", "auto"),
        seed=saved_cfg.get("seed", 42),
        num_workers=saved_cfg.get("num_workers", 0),
        checkpoint_dir=os.path.dirname(checkpoint_path)
    )

    # 3. Build Datasets
    train_dataset = ForensicImageDataset.from_manifest_json(manifest_to_use, split="train", strict_validation=True)
    val_dataset = ForensicImageDataset.from_manifest_json(manifest_to_use, split="val", strict_validation=True)

    train_loader = DataLoader(train_dataset, batch_size=train_config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=train_config.batch_size, shuffle=False, num_workers=0)

    # 4. Initialize Engine and Resume
    engine = TrainingEngine(model=model, config=train_config)
    results = engine.fit(train_loader=train_loader, val_loader=val_loader, resume_checkpoint=checkpoint_path)
    logger.info(f"Resumed training finished. Best metric: {results['best_metric_value']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Resume TRUTHNET Image Classifier Training.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file to resume from.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional dataset manifest override.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional new total target epochs.")
    args = parser.parse_args()

    resume_training(checkpoint_path=args.checkpoint, manifest_path=args.manifest, total_epochs=args.epochs)


if __name__ == "__main__":
    main()
