"""
TRUTHNET Image Classifier Evaluation Engine
Evaluates a selected model checkpoint on held-out test splits.
Generates metrics.json, predictions.csv, and confusion matrix reports.

Usage:
  python -m ml.evaluation.evaluate_image_classifier --checkpoint path/to/best.pt --manifest data/manifests/benchmark.json --split test
"""

import os
import sys
import argparse
import json
import csv
import time
from typing import Dict, Any, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.datasets.image_dataset import ForensicImageDataset
from ml.datasets.transforms import get_evaluation_transforms
from ml.training.training_engine import TrainingEngine, TrainingConfig
from ml.image_detection.model_factory import ModelFactory

def evaluate_checkpoint_on_split(
    checkpoint_path: str,
    manifest_path: str,
    split: str = "test",
    batch_size: int = 16,
    output_dir: Optional[str] = None,
    device: str = "auto"
) -> Dict[str, Any]:
    """
    Evaluates model checkpoint strictly on the specified evaluation split.
    Guarantees no training data contamination.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # 1. Resolve device
    target_device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu")

    # 2. Load checkpoint metadata and weights
    ckpt = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    arch_config = ckpt.get("model_architecture", {})
    model_name = arch_config.get("model_name", "efficientnet_b0")

    model = ModelFactory.create(
        model_name=model_name,
        num_classes=arch_config.get("num_classes", 2),
        dropout_rate=arch_config.get("dropout_rate", 0.3),
        pretrained=False
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()

    # 3. Load dataset split with deterministic evaluation transforms
    transform = get_evaluation_transforms(image_size=(224, 224))
    dataset = ForensicImageDataset.from_manifest_json(
        json_path=manifest_path,
        split=split,
        transform=transform,
        strict_validation=True
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # 4. Run evaluation
    engine = TrainingEngine(model=model, config=TrainingConfig(device=str(target_device)))
    t0 = time.time()
    val_loss, metrics, y_true, y_probs = engine.evaluate(dataloader)
    duration = round(time.time() - t0, 2)

    metrics["eval_duration_seconds"] = duration
    metrics["split"] = split
    metrics["checkpoint_path"] = checkpoint_path
    metrics["manifest_path"] = manifest_path

    # 5. Save results to output_dir if specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        metrics_file = os.path.join(output_dir, "metrics.json")
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        # Save per-sample predictions CSV
        pred_csv = os.path.join(output_dir, "predictions.csv")
        with open(pred_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "file_path", "actual_label", "predicted_label", "real_prob", "fake_prob"])
            for idx in range(len(dataset)):
                sample = dataset.samples[idx]
                actual = int(y_true[idx])
                fake_p = float(y_probs[idx, 1])
                real_p = float(y_probs[idx, 0])
                predicted = 1 if fake_p >= 0.5 else 0
                writer.writerow([
                    sample.sample_id,
                    sample.file_path,
                    actual,
                    predicted,
                    round(real_p, 4),
                    round(fake_p, 4)
                ])

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate TRUTHNET Image Classifier Checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt).")
    parser.add_argument("--manifest", type=str, required=True, help="Path to dataset manifest (.json).")
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate ('val' or 'test').")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for evaluation.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save evaluation artifacts.")
    args = parser.parse_args()

    results = evaluate_checkpoint_on_split(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        split=args.split,
        batch_size=args.batch_size,
        output_dir=args.output_dir
    )

    print("\n" + "=" * 60)
    print(f"TRUTHNET TEST EVALUATION REPORT [{args.split.upper()} SPLIT]")
    print("=" * 60)
    print(json.dumps(results, indent=2))
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
