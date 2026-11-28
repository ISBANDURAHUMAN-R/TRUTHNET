"""
TRUTHNET Checkpoint Management Engine
Provides atomic checkpoint saving, recovery from interruptions, optimizer/scheduler restoration,
and structured metadata logging for reproducible deepfake forensic models.
"""

import os
import json
import logging
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import numpy as np

logger = logging.getLogger(__name__)

class CheckpointError(Exception):
    """Raised on checkpoint corruption, missing keys, or incompatible architectures."""
    pass


class CheckpointManager:
    """
    Manages atomic saving and loading of model weights, optimizer states,
    learning-rate scheduler states, and forensic experiment metadata.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        metric_name: str = "val_loss",
        mode: str = "min"
    ):
        self.checkpoint_dir = checkpoint_dir
        self.metric_name = metric_name
        self.mode = mode.lower()
        assert self.mode in ("min", "max"), "mode must be 'min' or 'max'"

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.best_metric = float("inf") if self.mode == "min" else float("-inf")
        self.metadata_path = os.path.join(self.checkpoint_dir, "metadata.json")

    def _is_better(self, current: float) -> bool:
        """Determines if the current metric strictly improves on the best recorded score."""
        if current is None:
            return False
        if self.mode == "min":
            return current < self.best_metric
        return current > self.best_metric

    def save_checkpoint(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        metrics: Dict[str, Any],
        config: Dict[str, Any],
        scaler: Optional[Any] = None,
        early_stopping_counter: int = 0
    ) -> Dict[str, str]:
        """
        Saves latest checkpoint atomically. If metrics improve on best validation,
        updates best.pt and metadata.json.
        """
        checkpoint_data = {
            "epoch": epoch,
            "model_architecture": getattr(model, "get_config", lambda: {})(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "early_stopping_counter": early_stopping_counter,
            "metrics": metrics,
            "config": config,
            "best_metric": self.best_metric,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state()
        }

        # 1. Atomic write for latest.pt
        latest_path = os.path.join(self.checkpoint_dir, "latest.pt")
        temp_latest = latest_path + ".tmp"
        torch.save(checkpoint_data, temp_latest)
        os.replace(temp_latest, latest_path)

        saved_files = {"latest": latest_path}

        # 2. Check if this is the best validation checkpoint
        current_val_metric = metrics.get(self.metric_name)
        if current_val_metric is not None and self._is_better(current_val_metric):
            self.best_metric = current_val_metric
            checkpoint_data["best_metric"] = self.best_metric

            best_path = os.path.join(self.checkpoint_dir, "best.pt")
            temp_best = best_path + ".tmp"
            torch.save(checkpoint_data, temp_best)
            os.replace(temp_best, best_path)
            saved_files["best"] = best_path
            logger.info(f"New best model saved at epoch {epoch} with {self.metric_name}={self.best_metric:.4f}")

        # 3. Write structured metadata.json
        meta_dict = {
            "checkpoint_dir": self.checkpoint_dir,
            "last_epoch": epoch,
            "best_metric_name": self.metric_name,
            "best_metric_value": self.best_metric,
            "metrics": metrics,
            "config": config
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta_dict, f, indent=2)

        return saved_files

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        device: torch.device = torch.device("cpu")
    ) -> Dict[str, Any]:
        """
        Restores model, optimizer, scheduler, and RNG state from a checkpoint.
        """
        if not os.path.exists(checkpoint_path):
            raise CheckpointError(f"Checkpoint file does not exist: {checkpoint_path}")

        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except Exception as e:
            raise CheckpointError(f"Failed to load checkpoint file: {e}")

        # Verify state dictionary presence
        if "model_state_dict" not in ckpt:
            raise CheckpointError("Invalid checkpoint: 'model_state_dict' missing.")

        model.load_state_dict(ckpt["model_state_dict"])

        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        # Restore RNG states if present
        if "torch_rng_state" in ckpt:
            try:
                torch.set_rng_state(ckpt["torch_rng_state"])
            except Exception:
                pass
        if "numpy_rng_state" in ckpt:
            try:
                np.random.set_state(ckpt["numpy_rng_state"])
            except Exception:
                pass

        self.best_metric = ckpt.get("best_metric", self.best_metric)

        return {
            "epoch": ckpt.get("epoch", 0),
            "best_metric": self.best_metric,
            "metrics": ckpt.get("metrics", {}),
            "config": ckpt.get("config", {}),
            "early_stopping_counter": ckpt.get("early_stopping_counter", 0)
        }
