"""
TRUTHNET Phase 5B — Held-Out Audio Classifier Evaluation Pipeline
Loads a verified trained checkpoint, evaluates strictly on test (or explicit val)
splits, prevents accidental train-split evaluation, computes EER/ROC-AUC/PR-AUC/F1,
and exports machine-readable reports and optional curve plots.
"""

import os
import csv
import json
import hashlib
from typing import Dict, Any, Optional, List
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, precision_recall_curve

from ml.datasets.dataset_manifest import DatasetManifest
from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.audio_dataset import ForensicAudioDataset
from ml.audio_forensics.model_factory import AudioModelFactory
from ml.audio_forensics.audio_checkpoint_manager import AudioCheckpointManager, AudioCheckpointError
from ml.audio_forensics.audio_metrics import compute_audio_metrics


class AudioEvaluationError(Exception):
    """Raised when evaluation is attempted on invalid splits or untrained checkpoints."""
    pass


class AudioEvaluator:
    """Evaluates trained LogMelAudioCNN checkpoints on held-out audio splits."""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        if not os.path.exists(checkpoint_path):
            raise AudioEvaluationError(f"Checkpoint file not found: {checkpoint_path}")

        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu")

        try:
            self.ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            AudioCheckpointManager.validate_compatibility(
                self.ckpt,
                expected_arch="logmel_cnn",
                expected_class_mapping={"BONAFIDE": 0, "SPOOF": 1}
            )
        except AudioCheckpointError as e:
            raise AudioEvaluationError(str(e)) from e
        except Exception as e:
            raise AudioEvaluationError(f"Failed to load checkpoint: {e}") from e

        arch = self.ckpt.get("model_architecture", {})
        self.model = AudioModelFactory.create(
            arch.get("model_name", "logmel_cnn"),
            num_classes=arch.get("num_classes", 2),
            dropout_rate=arch.get("dropout_rate", 0.3),
            n_mels=arch.get("n_mels", 80)
        )
        self.model.load_state_dict(self.ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        h = hashlib.sha256()
        with open(checkpoint_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        self.checkpoint_sha256 = h.hexdigest()

    @staticmethod
    def _render_curve_png(xs: np.ndarray, ys: np.ndarray, title: str, xlabel: str, ylabel: str, output_path: str):
        w, h = 500, 400
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        pad = 55
        pw, ph = w - 2 * pad, h - 2 * pad
        cv2.rectangle(canvas, (pad, pad), (pad + pw, pad + ph), (90, 95, 105), 1)
        cv2.putText(canvas, title, (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 235, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, xlabel, (w // 2 - 40, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 185, 195), 1)
        cv2.putText(canvas, ylabel, (8, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 185, 195), 1)

        pts = []
        for xv, yv in zip(xs, ys):
            px = int(pad + np.clip(float(xv), 0.0, 1.0) * pw)
            py = int(pad + (1.0 - np.clip(float(yv), 0.0, 1.0)) * ph)
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (60, 180, 255), 2)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)

    @torch.no_grad()
    def evaluate(
        self,
        manifest_path: str,
        split: str = "test",
        batch_size: int = 16,
        threshold: float = 0.5,
        output_dir: Optional[str] = None,
        pretty_json: bool = True
    ) -> Dict[str, Any]:
        if split == "train":
            raise AudioEvaluationError(
                "Refusing to evaluate on 'train' split. Use 'test' (or 'val' for explicit validation checks)."
            )
        if split not in ("test", "val"):
            raise AudioEvaluationError(f"Unsupported evaluation split: '{split}'. Expected 'test' or 'val'.")
        if not os.path.exists(manifest_path):
            raise AudioEvaluationError(f"Dataset manifest not found: {manifest_path}")

        manifest = DatasetManifest.load_json(manifest_path)
        fcfg = self.ckpt.get("feature_config", {})
        cfg = AudioForensicsConfig(
            target_sample_rate=fcfg.get("target_sample_rate", 16000),
            n_fft=fcfg.get("n_fft", 1024),
            hop_length=fcfg.get("hop_length", 256),
            n_mels=fcfg.get("n_mels", 80)
        )
        dataset = ForensicAudioDataset.from_manifest(manifest, split=split, config=cfg)
        if len(dataset) == 0:
            raise AudioEvaluationError(f"No audio samples found in split='{split}'.")

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        all_labels: List[int] = []
        all_probs: List[List[float]] = []

        for inputs, labels, _ in loader:
            inputs = inputs.to(self.device)
            logits = self.model(inputs)
            probs = torch.softmax(logits, dim=1)
            all_labels.extend(labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

        y_true = np.array(all_labels, dtype=int)
        y_probs = np.array(all_probs, dtype=float)
        metrics = compute_audio_metrics(y_true=y_true, y_pred_probs=y_probs, threshold=threshold)

        summary = {
            "evaluation_split": split,
            "checkpoint_filename": os.path.basename(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_epoch": self.ckpt.get("epoch"),
            "model_name": self.ckpt.get("model_architecture", {}).get("model_name", "logmel_cnn"),
            "metrics": metrics
        }

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            indent = 2 if pretty_json else None

            with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=indent, allow_nan=False)

            with open(os.path.join(output_dir, "confusion_matrix.json"), "w", encoding="utf-8") as f:
                json.dump(metrics["confusion_matrix"], f, indent=indent, allow_nan=False)

            with open(os.path.join(output_dir, "evaluation_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=indent, allow_nan=False)

            # Traceable predictions CSV (no private absolute file paths)
            pred_csv = os.path.join(output_dir, "predictions.csv")
            with open(pred_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "sample_id", "sha256", "split", "actual_label",
                    "predicted_label", "bonafide_prob", "spoof_prob"
                ])
                for idx, sample in enumerate(dataset.samples):
                    bp = float(y_probs[idx, 0])
                    sp = float(y_probs[idx, 1])
                    pred_lbl = 1 if sp >= threshold else 0
                    writer.writerow([
                        sample.sample_id,
                        sample.sha256,
                        split,
                        int(y_true[idx]),
                        pred_lbl,
                        round(bp, 6),
                        round(sp, 6)
                    ])

            # Render ROC & PR curves only when both classes exist
            if len(np.unique(y_true)) == 2:
                fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1], pos_label=1)
                self._render_curve_png(
                    fpr, tpr, f"ROC Curve (AUC={metrics['roc_auc']})", "FPR", "TPR",
                    os.path.join(output_dir, "roc_curve.png")
                )
                prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_probs[:, 1], pos_label=1)
                self._render_curve_png(
                    rec_arr, prec_arr, f"PR Curve (AP={metrics['pr_auc']})", "Recall", "Precision",
                    os.path.join(output_dir, "precision_recall_curve.png")
                )

        return summary
