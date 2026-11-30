"""
TRUTHNET Phase 7F — Multimodal Evaluator
Computes held-out metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix,
Brier Score, ECE), handles single-class edge cases honestly, and exports CSV/JSON results.
"""

import csv
import json
import os
from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from ml.multimodal_intelligence.dataset import MultimodalManifestDataset, collate_multimodal_batch
from ml.multimodal_intelligence.feature_normalizer import TrainingOnlyFeatureNormalizer
from ml.multimodal_intelligence.feature_encoder import MultimodalFeatureEncoder
from ml.multimodal_intelligence.checkpoint_manager import MultimodalCheckpointManager
from ml.multimodal_intelligence.training_engine import build_multimodal_model
from ml.multimodal_intelligence.calibration import (
    TemperatureScaler,
    compute_brier_score,
    compute_expected_calibration_error,
)


def compute_classification_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if y.size == 0:
        raise ValueError("Cannot evaluate on 0 samples.")

    preds = np.argmax(p, axis=1)
    p_pos = p[:, 1]
    unique_classes = np.unique(y)

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    unavailable_reasons: List[str] = []

    if unique_classes.size < 2:
        unavailable_reasons.append("Single class in evaluation split; ROC-AUC and PR-AUC are undefined.")
    else:
        roc_auc = round(float(roc_auc_score(y, p_pos)), 6)
        pr_auc = round(float(average_precision_score(y, p_pos)), 6)

    cm = confusion_matrix(y, preds, labels=[0, 1]).tolist()
    return {
        "num_samples": int(y.size),
        "accuracy": round(float(accuracy_score(y, preds)), 6),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 6),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": round(compute_brier_score(p, y, positive_class=1), 6),
        "ece": round(compute_expected_calibration_error(p, y, n_bins=10), 6),
        "confusion_matrix": cm,
        "unavailable_metric_reasons": unavailable_reasons,
    }


class MultimodalEvaluator:
    """Evaluates a trained multimodal checkpoint on a specified held-out dataset split."""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu"
        )
        self.ckpt = MultimodalCheckpointManager.load_checkpoint(
            checkpoint_path, require_trained=True, map_location=str(self.device)
        )
        self.model = build_multimodal_model(self.ckpt["model_architecture"]).to(self.device)
        self.model.load_state_dict(self.ckpt["model_state_dict"])
        self.model.eval()

        self.normalizers: Dict[str, TrainingOnlyFeatureNormalizer] = {}
        for mod, st in (self.ckpt.get("normalizers") or {}).items():
            self.normalizers[mod] = TrainingOnlyFeatureNormalizer().load_state_dict(st)

        self.scaler = TemperatureScaler()
        if self.ckpt.get("calibration"):
            self.scaler.load_meta(self.ckpt["calibration"])

    @torch.no_grad()
    def evaluate(
        self,
        dataset: MultimodalManifestDataset,
        split_name: str = "test",
        batch_size: int = 32,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        if split_name.lower() == "train":
            raise ValueError("Refusing to label 'train' split evaluation as held-out evaluation.")
        if len(dataset) == 0:
            raise ValueError(f"Evaluation dataset for split '{split_name}' is empty.")

        dataset.apply_normalizers(self.normalizers)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda items: collate_multimodal_batch(items, device=str(self.device)),
        )

        all_probs: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_ids: List[str] = []
        all_sources: List[str] = []

        for batch in loader:
            out = self.model(
                features=batch["features"],
                modality_mask=batch["modality_mask"],
                temporal_seq=batch["temporal"]["sequence"],
                temporal_timestamps=batch["temporal"]["timestamps"],
                temporal_mask=batch["temporal"]["valid_mask"],
            )
            logits = out["logits"]
            if self.scaler.fitted:
                logits = self.scaler(logits)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(batch["labels"].cpu().numpy())
            all_ids.extend(batch["sample_ids"])
            all_sources.extend(batch["source_datasets"])

        probs_np = np.concatenate(all_probs, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)
        overall = compute_classification_metrics(labels_np, probs_np)

        # Per-dataset breakdown
        per_dataset: Dict[str, Any] = {}
        for src in sorted(set(all_sources)):
            idxs = [i for i, s in enumerate(all_sources) if s == src]
            per_dataset[src] = compute_classification_metrics(labels_np[idxs], probs_np[idxs])

        report = {
            "split": split_name,
            "checkpoint_path": self.checkpoint_path,
            "architecture": self.ckpt["model_architecture"].get("architecture"),
            "calibrated": self.scaler.fitted,
            "temperature": self.scaler.temperature,
            "overall_metrics": overall,
            "per_dataset_metrics": per_dataset,
        }

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            json_path = os.path.join(output_dir, f"eval_{split_name}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, allow_nan=False)

            csv_path = os.path.join(output_dir, f"predictions_{split_name}.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["sample_id", "source_dataset", "label", "prob_authentic", "prob_manipulated", "pred"])
                preds = np.argmax(probs_np, axis=1)
                for sid, src, y_val, p_row, pr in zip(all_ids, all_sources, labels_np, probs_np, preds):
                    writer.writerow([sid, src, int(y_val), float(p_row[0]), float(p_row[1]), int(pr)])
            report["artifacts"] = {"json": json_path, "csv": csv_path}

        return report
