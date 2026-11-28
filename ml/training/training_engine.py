"""
TRUTHNET Controlled Training Engine
Executes reproducible training, validation, early stopping, and metric tracking
for deepfake image forensic models.
"""

import os
import time
import json
import logging
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.evaluation.metrics import compute_forensic_metrics
from ml.training.checkpoint_manager import CheckpointManager

logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    model_name: str = "efficientnet_b0"
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 20
    optimizer: str = "AdamW"
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    loss_fn: str = "CrossEntropyLoss"
    scheduler: str = "ReduceLROnPlateau"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    early_stopping_patience: int = 5
    early_stopping_metric: str = "val_loss"
    early_stopping_mode: str = "min"
    gradient_clipping: float = 1.0
    mixed_precision: bool = False
    device: str = "auto"
    seed: int = 42
    num_workers: int = 0
    checkpoint_dir: str = "ml/checkpoints/image_classifier/efficientnet_b0"
    experiment_id: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrainingEngine:
    """
    Controlled deep learning training engine for forensic models.
    Supports gradient clipping, learning-rate scheduling, early stopping,
    and automatic CPU/CUDA hardware fallback.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        checkpoint_manager: Optional[CheckpointManager] = None
    ):
        self.model = model
        self.config = config
        self._set_seed(config.seed)
        self.device = self._resolve_device(config.device)
        self.model.to(self.device)

        # Build loss criterion
        self.criterion = nn.CrossEntropyLoss()

        # Build optimizer
        self.optimizer = self._build_optimizer()

        # Build learning-rate scheduler
        self.scheduler = self._build_scheduler()

        # Mixed precision setup (Only enabled if CUDA is available and requested)
        self.use_amp = config.mixed_precision and self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        # Checkpoint manager
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(
            checkpoint_dir=config.checkpoint_dir,
            metric_name=config.early_stopping_metric,
            mode=config.early_stopping_mode
        )

        self.history: List[Dict[str, Any]] = []

    def _set_seed(self, seed: int):
        """Sets random seeds across Python, NumPy, and PyTorch for deterministic execution."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _resolve_device(self, device_str: str) -> torch.device:
        """Resolves target compute device with clean CPU fallback."""
        if device_str == "auto":
            if torch.cuda.is_available():
                chosen = torch.device("cuda")
                logger.info(f"CUDA accelerator detected: {torch.cuda.get_device_name(0)}")
            else:
                chosen = torch.device("cpu")
                logger.info("No CUDA GPU detected. Executing on CPU.")
            return chosen
        return torch.device(device_str)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_name = self.config.optimizer.lower()
        lr = self.config.learning_rate
        wd = self.config.weight_decay

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        if opt_name == "adamw":
            return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
        elif opt_name == "adam":
            return torch.optim.Adam(trainable_params, lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            return torch.optim.SGD(trainable_params, lr=lr, momentum=0.9, weight_decay=wd)
        else:
            raise ValueError(f"Unsupported optimizer: {self.config.optimizer}")

    def _build_scheduler(self) -> Optional[Any]:
        sched_name = self.config.scheduler.lower()
        if sched_name == "reducelronplateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=self.config.early_stopping_mode,
                factor=self.config.scheduler_factor,
                patience=self.config.scheduler_patience
            )
        elif sched_name == "cosineannealinglr":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs
            )
        elif sched_name in ("none", ""):
            return None
        return None

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Trains for one epoch, returning average loss and accuracy."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels, _ in dataloader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(images)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                if self.config.gradient_clipping > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clipping)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                if self.config.gradient_clipping > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clipping)
                self.optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

        epoch_loss = running_loss / max(1, total)
        epoch_acc = correct / max(1, total)
        return {"train_loss": round(epoch_loss, 4), "train_accuracy": round(epoch_acc, 4)}

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
        """
        Evaluates model over full dataset split with gradients disabled.
        Computes exact global metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC).
        """
        self.model.eval()
        running_loss = 0.0
        all_labels = []
        all_probs = []

        for images, labels, _ in dataloader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)

            running_loss += loss.item() * labels.size(0)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

        val_loss = running_loss / max(1, len(all_labels))
        val_loss = round(val_loss, 4)

        y_true = np.array(all_labels)
        y_probs = np.array(all_probs)

        metrics = compute_forensic_metrics(y_true=y_true, y_pred_probs=y_probs)
        metrics["loss"] = val_loss

        return val_loss, metrics, y_true, y_probs

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_checkpoint: Optional[str] = None
    ) -> Dict[str, Any]:
        """Full training loop with metrics logging, checkpointing, and early stopping."""
        start_epoch = 1
        early_stopping_counter = 0

        # Resume from checkpoint if requested
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            resumed_state = self.checkpoint_manager.load_checkpoint(
                resume_checkpoint,
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler,
                device=self.device
            )
            start_epoch = resumed_state["epoch"] + 1
            early_stopping_counter = resumed_state.get("early_stopping_counter", 0)
            logger.info(f"Resumed training from epoch {start_epoch}")

        total_training_start = time.time()
        best_epoch = start_epoch

        for epoch in range(start_epoch, self.config.epochs + 1):
            epoch_t0 = time.time()
            current_lr = self.optimizer.param_groups[0]["lr"]

            # 1. Training pass
            train_results = self.train_epoch(train_loader)

            # 2. Validation pass
            val_loss, val_metrics, _, _ = self.evaluate(val_loader)

            # 3. Step scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    metric_to_step = val_loss if self.config.early_stopping_metric == "val_loss" else val_metrics.get(self.config.early_stopping_metric, val_loss)
                    self.scheduler.step(metric_to_step)
                else:
                    self.scheduler.step()

            epoch_duration = round(time.time() - epoch_t0, 2)

            epoch_record = {
                "epoch": epoch,
                "learning_rate": current_lr,
                "duration_seconds": epoch_duration,
                "train_loss": train_results["train_loss"],
                "train_accuracy": train_results["train_accuracy"],
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1_score"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_confusion_matrix": val_metrics["confusion_matrix"]
            }
            self.history.append(epoch_record)

            logger.info(
                f"[Epoch {epoch:02d}/{self.config.epochs:02d}] "
                f"Train Loss: {train_results['train_loss']:.4f} Acc: {train_results['train_accuracy']:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1_score']:.4f} | "
                f"LR: {current_lr:.6f} ({epoch_duration}s)"
            )

            # 4. Checkpoint management
            save_metrics = {f"val_{k}": v for k, v in val_metrics.items()}
            save_metrics["val_loss"] = val_loss

            saved = self.checkpoint_manager.save_checkpoint(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                metrics=save_metrics,
                config=self.config.to_dict(),
                scaler=self.scaler,
                early_stopping_counter=early_stopping_counter
            )

            if "best" in saved:
                best_epoch = epoch
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1

            # 5. Early stopping check
            if early_stopping_counter >= self.config.early_stopping_patience:
                logger.info(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"No improvement in {self.config.early_stopping_metric} for {self.config.early_stopping_patience} epochs."
                )
                break

        total_duration = round(time.time() - total_training_start, 2)

        return {
            "total_epochs": len(self.history),
            "best_epoch": best_epoch,
            "best_metric_value": self.checkpoint_manager.best_metric,
            "total_duration_seconds": total_duration,
            "history": self.history
        }
