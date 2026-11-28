"""
TRUTHNET Phase 5B — Audio Training Engine
Reproducible PyTorch training and validation engine for LogMelAudioCNN.
Supports AdamW, CrossEntropyLoss, LR scheduling, gradient clipping, early stopping,
resume training, strict numerical stability guards, and JSON/CSV history persistence.
"""

import os
import csv
import json
import time
import random
import logging
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.audio_forensics.model_factory import AudioModelFactory
from ml.audio_forensics.audio_metrics import compute_audio_metrics
from ml.audio_forensics.audio_checkpoint_manager import AudioCheckpointManager

logger = logging.getLogger(__name__)


@dataclass
class AudioTrainingConfig:
    model_name: str = "logmel_cnn"
    num_classes: int = 2
    dropout_rate: float = 0.3
    target_sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    max_time_frames: int = 188

    batch_size: int = 16
    epochs: int = 20
    optimizer: str = "AdamW"
    learning_rate: float = 0.0005
    weight_decay: float = 0.0001
    scheduler: str = "ReduceLROnPlateau"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    gradient_clipping: float = 1.0
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0

    early_stopping_enabled: bool = True
    early_stopping_metric: str = "val_loss"
    early_stopping_mode: str = "min"
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.0001
    early_stopping_min_epochs: int = 3

    checkpoint_dir: str = "ml/checkpoints/audio_classifier"
    manifest_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def feature_dict(self) -> Dict[str, Any]:
        return {
            "target_sample_rate": self.target_sample_rate,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "n_mels": self.n_mels,
            "max_time_frames": self.max_time_frames
        }


class AudioTrainingEngine:
    """Controlled training, validation, and resumption engine for LogMelAudioCNN."""

    def __init__(
        self,
        config: AudioTrainingConfig,
        model: Optional[nn.Module] = None,
        checkpoint_manager: Optional[AudioCheckpointManager] = None
    ):
        self.config = config
        self._set_seed(config.seed)
        self.device = self._resolve_device(config.device)

        self.model = model or AudioModelFactory.create(
            config.model_name,
            num_classes=config.num_classes,
            dropout_rate=config.dropout_rate,
            n_mels=config.n_mels
        )
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.checkpoint_manager = checkpoint_manager or AudioCheckpointManager(
            checkpoint_dir=config.checkpoint_dir,
            metric_name=config.early_stopping_metric,
            mode=config.early_stopping_mode
        )
        self.history: List[Dict[str, Any]] = []

    @staticmethod
    def _set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        name = self.config.optimizer.lower()
        params = [p for p in self.model.parameters() if p.requires_grad]
        if name == "adamw":
            return torch.optim.AdamW(params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        if name == "adam":
            return torch.optim.Adam(params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        if name == "sgd":
            return torch.optim.SGD(params, lr=self.config.learning_rate, momentum=0.9, weight_decay=self.config.weight_decay)
        raise ValueError(f"Unsupported optimizer: {self.config.optimizer}")

    def _build_scheduler(self) -> Optional[Any]:
        name = (self.config.scheduler or "").lower()
        if name == "reducelronplateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=self.config.early_stopping_mode,
                factor=self.config.scheduler_factor,
                patience=self.config.scheduler_patience
            )
        if name == "cosineannealinglr":
            return torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, self.config.epochs))
        if name in ("none", ""):
            return None
        raise ValueError(f"Unsupported scheduler: {self.config.scheduler}")

    def _validate_batch(self, inputs: torch.Tensor, labels: torch.Tensor):
        if inputs.ndim != 4 or inputs.shape[1] != 1 or inputs.shape[2] != self.config.n_mels:
            raise ValueError(
                f"Invalid audio batch shape {tuple(inputs.shape)}. Expected (B, 1, {self.config.n_mels}, T)."
            )
        if not torch.all(torch.isfinite(inputs)):
            raise ValueError("Input audio batch contains non-finite (NaN or Inf) values.")
        if not torch.all((labels == 0) | (labels == 1)):
            raise ValueError(f"Invalid labels in batch: {labels.tolist()}. Expected only 0 (BONAFIDE) and 1 (SPOOF).")

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        if len(train_loader) == 0:
            raise ValueError("Training DataLoader is empty.")

        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels, _ in train_loader:
            self._validate_batch(inputs, labels)
            inputs = inputs.to(self.device)
            labels = labels.to(self.device, dtype=torch.long)

            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered: {loss.item()}")

            loss.backward()
            if self.config.gradient_clipping > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clipping)
            self.optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            total += bs

        if total == 0:
            raise ValueError("Training DataLoader yielded 0 samples.")

        return {
            "train_loss": round(running_loss / total, 6),
            "train_accuracy": round(correct / total, 4)
        }

    @torch.no_grad()
    def evaluate(self, eval_loader: DataLoader) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
        if len(eval_loader) == 0:
            raise ValueError("Validation DataLoader is empty.")

        self.model.eval()
        running_loss = 0.0
        all_labels: List[int] = []
        all_probs: List[List[float]] = []

        for inputs, labels, _ in eval_loader:
            self._validate_batch(inputs, labels)
            inputs = inputs.to(self.device)
            labels = labels.to(self.device, dtype=torch.long)

            logits = self.model(inputs)
            loss = self.criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss encountered: {loss.item()}")

            probs = torch.softmax(logits, dim=1)
            running_loss += float(loss.item()) * labels.size(0)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

        if not all_labels:
            raise ValueError("Validation DataLoader yielded 0 samples.")

        val_loss = round(running_loss / len(all_labels), 6)
        y_true = np.array(all_labels, dtype=int)
        y_probs = np.array(all_probs, dtype=float)
        metrics = compute_audio_metrics(y_true=y_true, y_pred_probs=y_probs)
        metrics["loss"] = val_loss
        return val_loss, metrics, y_true, y_probs

    def _save_history_artifacts(self, summary: Dict[str, Any]):
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        hist_json = os.path.join(self.config.checkpoint_dir, "history.json")
        with open(hist_json, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        hist_csv = os.path.join(self.config.checkpoint_dir, "history.csv")
        if self.history:
            fieldnames = list(self.history[0].keys())
            with open(hist_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.history)

        summary_json = os.path.join(self.config.checkpoint_dir, "training_summary.json")
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_checkpoint: Optional[str] = None
    ) -> Dict[str, Any]:
        start_epoch = 1
        early_stopping_counter = 0
        best_tracked_val = (
            float("inf") if self.config.early_stopping_mode == "min" else float("-inf")
        )
        best_epoch = None

        if resume_checkpoint:
            resumed = self.checkpoint_manager.load_checkpoint(
                checkpoint_path=resume_checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                expected_arch=self.config.model_name,
                expected_n_mels=self.config.n_mels,
                expected_sample_rate=self.config.target_sample_rate,
                device=self.device
            )
            start_epoch = resumed["epoch"] + 1
            early_stopping_counter = resumed["early_stopping_counter"]
            self.history = resumed["training_history"]
            best_tracked_val = resumed["best_metric"]
            if self.history:
                best_epoch = self.history[-1].get("epoch")

        total_t0 = time.time()
        stopped_early = False

        for epoch in range(start_epoch, self.config.epochs + 1):
            ep_t0 = time.time()
            lr_now = float(self.optimizer.param_groups[0]["lr"])

            train_res = self.train_epoch(train_loader)
            val_loss, val_metrics, _, _ = self.evaluate(val_loader)

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    step_val = val_loss if self.config.early_stopping_metric == "val_loss" else (
                        val_metrics.get(self.config.early_stopping_metric.replace("val_", ""), val_loss) or val_loss
                    )
                    self.scheduler.step(step_val)
                else:
                    self.scheduler.step()

            ep_dur = round(time.time() - ep_t0, 3)

            record = {
                "epoch": epoch,
                "learning_rate": lr_now,
                "elapsed_seconds": ep_dur,
                "train_loss": train_res["train_loss"],
                "train_accuracy": train_res["train_accuracy"],
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1_score"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_eer": val_metrics["eer"]
            }
            self.history.append(record)

            # Determine monitored value for early stopping
            metric_key = self.config.early_stopping_metric
            monitored = val_loss if metric_key == "val_loss" else record.get(metric_key)

            improved = False
            if monitored is not None:
                if self.config.early_stopping_mode == "min":
                    improved = monitored < (best_tracked_val - self.config.early_stopping_min_delta)
                else:
                    improved = monitored > (best_tracked_val + self.config.early_stopping_min_delta)

            if improved:
                best_tracked_val = float(monitored)
                best_epoch = epoch
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1

            ckpt_metrics = {
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1_score"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_eer": val_metrics["eer"]
            }
            self.checkpoint_manager.save_checkpoint(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                metrics=ckpt_metrics,
                feature_config=self.config.feature_dict(),
                training_config=self.config.to_dict(),
                training_history=self.history,
                early_stopping_counter=early_stopping_counter,
                manifest_sha256=self.config.manifest_sha256
            )

            if (
                self.config.early_stopping_enabled
                and epoch >= self.config.early_stopping_min_epochs
                and early_stopping_counter >= self.config.early_stopping_patience
            ):
                stopped_early = True
                break

        summary = {
            "model_name": self.config.model_name,
            "device": str(self.device),
            "epochs_completed": len(self.history),
            "best_epoch": best_epoch,
            "best_metric_name": self.config.early_stopping_metric,
            "best_metric_value": self.checkpoint_manager.best_metric,
            "stopped_early": stopped_early,
            "total_duration_seconds": round(time.time() - total_t0, 3),
            "checkpoint_dir": self.config.checkpoint_dir
        }
        self._save_history_artifacts(summary)
        return {**summary, "history": self.history}
