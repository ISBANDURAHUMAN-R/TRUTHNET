"""
TRUTHNET Image Classifier Training CLI
Launches controlled model training and validation using YAML configurations.

Usage:
  python -m ml.training.train_image_classifier --config experiments/configs/efficientnet_b0.yaml
"""

import os
import sys
import argparse
import logging
import yaml
from torch.utils.data import DataLoader

from ml.image_detection.model_factory import ModelFactory
from ml.datasets.image_dataset import ForensicImageDataset, DatasetIntegrityError
from ml.training.training_engine import TrainingEngine, TrainingConfig
from ml.training.checkpoint_manager import CheckpointManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_image_classifier")

def run_training(config_path: str, manifest_override: str = None, epochs_override: int = None):
    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve manifest path
    manifest_path = manifest_override or cfg["data"]["manifest_path"]
    if not os.path.exists(manifest_path):
        logger.error(
            f"Dataset manifest not found at: {manifest_path}.\n"
            "Action required: Create or supply a validated dataset manifest before launching training."
        )
        sys.exit(1)

    batch_size = cfg["data"].get("batch_size", 16)
    num_workers = cfg["data"].get("num_workers", 0)

    # 1. Build Datasets
    try:
        train_dataset = ForensicImageDataset.from_manifest_json(
            json_path=manifest_path,
            split="train",
            strict_validation=True
        )
        val_dataset = ForensicImageDataset.from_manifest_json(
            json_path=manifest_path,
            split="val",
            strict_validation=True
        )
    except DatasetIntegrityError as e:
        logger.error(f"Dataset integrity verification failed: {e}")
        sys.exit(1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    logger.info(
        f"Loaded training split: {len(train_dataset)} samples ({train_dataset.get_class_distribution()})"
    )
    logger.info(
        f"Loaded validation split: {len(val_dataset)} samples ({val_dataset.get_class_distribution()})"
    )

    # 2. Build Model
    model_cfg = cfg["model"]
    model = ModelFactory.create(
        model_name=model_cfg.get("name", "efficientnet_b0"),
        num_classes=model_cfg.get("num_classes", 2),
        dropout_rate=model_cfg.get("dropout_rate", 0.3),
        pretrained=model_cfg.get("pretrained", True),
        freeze_backbone=model_cfg.get("freeze_backbone", False)
    )

    # 3. Build Training Engine
    train_cfg_dict = cfg["training"]
    epochs = epochs_override or train_cfg_dict.get("epochs", 20)

    train_config = TrainingConfig(
        model_name=model_cfg.get("name", "efficientnet_b0"),
        image_size=cfg["data"].get("image_size", 224),
        batch_size=batch_size,
        epochs=epochs,
        optimizer=train_cfg_dict.get("optimizer", "AdamW"),
        learning_rate=float(train_cfg_dict.get("learning_rate", 0.0001)),
        weight_decay=float(train_cfg_dict.get("weight_decay", 0.0001)),
        scheduler=train_cfg_dict.get("scheduler", "ReduceLROnPlateau"),
        scheduler_factor=float(train_cfg_dict.get("scheduler_factor", 0.5)),
        scheduler_patience=int(train_cfg_dict.get("scheduler_patience", 2)),
        early_stopping_patience=int(train_cfg_dict.get("early_stopping_patience", 5)),
        early_stopping_metric=train_cfg_dict.get("early_stopping_metric", "val_loss"),
        early_stopping_mode=train_cfg_dict.get("early_stopping_mode", "min"),
        gradient_clipping=float(train_cfg_dict.get("gradient_clipping", 1.0)),
        mixed_precision=bool(train_cfg_dict.get("mixed_precision", False)),
        device=train_cfg_dict.get("device", "auto"),
        seed=cfg.get("experiment", {}).get("seed", 42),
        num_workers=num_workers,
        checkpoint_dir=train_cfg_dict.get("checkpoint_dir", "ml/checkpoints/image_classifier/efficientnet_b0")
    )

    engine = TrainingEngine(model=model, config=train_config)

    # 4. Execute Training
    logger.info(f"Starting training run for {epochs} epochs on device: {engine.device}...")
    results = engine.fit(train_loader=train_loader, val_loader=val_loader)
    logger.info(
        f"Training completed successfully in {results['total_duration_seconds']}s. "
        f"Best epoch: {results['best_epoch']} with {train_config.early_stopping_metric}={results['best_metric_value']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Train TRUTHNET Image Deepfake Classifier.")
    parser.add_argument("--config", type=str, default="experiments/configs/efficientnet_b0.yaml", help="Path to config YAML.")
    parser.add_argument("--manifest", type=str, default=None, help="Override dataset manifest path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    args = parser.parse_args()

    run_training(config_path=args.config, manifest_override=args.manifest, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
