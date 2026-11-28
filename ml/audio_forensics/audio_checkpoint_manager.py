"""
TRUTHNET Phase 5B — Audio Checkpoint Manager
Atomic saving/loading of LogMelAudioCNN checkpoints with full RNG state,
feature config compatibility checks, and explicit 'trained: True' marking
only after >= 1 completed training epoch.
"""

import os
import json
import random
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
import numpy as np
import torch
import torch.nn as nn


class AudioCheckpointError(Exception):
    """Raised on corrupted, missing, or incompatible audio checkpoints."""
    pass


class AudioCheckpointManager:
    """Manages atomic persistence and compatibility validation for audio models."""

    SOFTWARE_VERSION = "5B.1.0"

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

    def _is_better(self, current: Optional[float]) -> bool:
        if current is None:
            return False
        return current < self.best_metric if self.mode == "min" else current > self.best_metric

    def save_checkpoint(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        metrics: Dict[str, Any],
        feature_config: Dict[str, Any],
        training_config: Dict[str, Any],
        training_history: List[Dict[str, Any]],
        early_stopping_counter: int,
        manifest_sha256: Optional[str] = None
    ) -> Dict[str, str]:
        if epoch < 1:
            raise AudioCheckpointError("Cannot mark checkpoint as trained before completing at least 1 epoch.")

        arch_cfg = getattr(model, "get_config", lambda: {"model_name": "logmel_cnn", "label_mapping": {"BONAFIDE": 0, "SPOOF": 1}})()

        payload = {
            "trained": True,
            "epoch": int(epoch),
            "best_metric": self.best_metric,
            "early_stopping_counter": int(early_stopping_counter),
            "model_architecture": arch_cfg,
            "class_mapping": arch_cfg.get("label_mapping", {"BONAFIDE": 0, "SPOOF": 1}),
            "feature_config": feature_config,
            "training_config": training_config,
            "training_history": training_history,
            "manifest_sha256": manifest_sha256,
            "software_version": self.SOFTWARE_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        }

        latest_path = os.path.join(self.checkpoint_dir, "latest.pt")
        tmp_latest = latest_path + ".tmp"
        torch.save(payload, tmp_latest)
        os.replace(tmp_latest, latest_path)
        saved = {"latest": latest_path}

        current_val = metrics.get(self.metric_name)
        if self._is_better(current_val):
            self.best_metric = float(current_val)
            payload["best_metric"] = self.best_metric
            best_path = os.path.join(self.checkpoint_dir, "best.pt")
            tmp_best = best_path + ".tmp"
            torch.save(payload, tmp_best)
            os.replace(tmp_best, best_path)
            saved["best"] = best_path

        meta_out = {
            "checkpoint_dir": self.checkpoint_dir,
            "last_epoch": int(epoch),
            "best_metric_name": self.metric_name,
            "best_metric_value": self.best_metric,
            "trained": True,
            "model_architecture": arch_cfg,
            "feature_config": feature_config,
            "manifest_sha256": manifest_sha256,
            "software_version": self.SOFTWARE_VERSION,
            "latest_metrics": metrics
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(meta_out, f, indent=2)

        return saved

    @staticmethod
    def validate_compatibility(
        ckpt: Dict[str, Any],
        expected_arch: str = "logmel_cnn",
        expected_class_mapping: Optional[Dict[str, int]] = None,
        expected_n_mels: Optional[int] = None,
        expected_sample_rate: Optional[int] = None
    ) -> None:
        if not ckpt.get("trained", False):
            raise AudioCheckpointError("Checkpoint is not marked trained (trained=False).")
        if "model_state_dict" not in ckpt:
            raise AudioCheckpointError("Checkpoint missing 'model_state_dict'.")

        arch = ckpt.get("model_architecture", {})
        if arch.get("model_name") != expected_arch:
            raise AudioCheckpointError(
                f"Incompatible architecture: expected '{expected_arch}', found '{arch.get('model_name')}'."
            )

        if expected_class_mapping is not None:
            ckpt_map = ckpt.get("class_mapping") or arch.get("label_mapping")
            if ckpt_map != expected_class_mapping:
                raise AudioCheckpointError(
                    f"Incompatible class mapping: expected {expected_class_mapping}, found {ckpt_map}."
                )

        fcfg = ckpt.get("feature_config", {})
        if expected_n_mels is not None and fcfg.get("n_mels") not in (None, expected_n_mels):
            raise AudioCheckpointError(
                f"Incompatible n_mels: expected {expected_n_mels}, found {fcfg.get('n_mels')}."
            )
        if expected_sample_rate is not None and fcfg.get("target_sample_rate") not in (None, expected_sample_rate):
            raise AudioCheckpointError(
                f"Incompatible sample_rate: expected {expected_sample_rate}, found {fcfg.get('target_sample_rate')}."
            )

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        expected_arch: str = "logmel_cnn",
        expected_n_mels: Optional[int] = None,
        expected_sample_rate: Optional[int] = None,
        device: torch.device = torch.device("cpu")
    ) -> Dict[str, Any]:
        if not os.path.exists(checkpoint_path):
            raise AudioCheckpointError(f"Checkpoint file not found: {checkpoint_path}")

        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except Exception as e:
            raise AudioCheckpointError(f"Corrupted or unreadable checkpoint file: {e}") from e

        self.validate_compatibility(
            ckpt,
            expected_arch=expected_arch,
            expected_class_mapping={"BONAFIDE": 0, "SPOOF": 1},
            expected_n_mels=expected_n_mels,
            expected_sample_rate=expected_sample_rate
        )

        try:
            model.load_state_dict(ckpt["model_state_dict"])
        except Exception as e:
            raise AudioCheckpointError(f"Failed to load model weights: {e}") from e

        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        # Restore RNG states safely
        if "python_rng_state" in ckpt:
            try:
                random.setstate(ckpt["python_rng_state"])
            except Exception:
                pass
        if "numpy_rng_state" in ckpt:
            try:
                np.random.set_state(ckpt["numpy_rng_state"])
            except Exception:
                pass
        if "torch_cpu_rng_state" in ckpt:
            try:
                torch.set_rng_state(ckpt["torch_cpu_rng_state"])
            except Exception:
                pass

        self.best_metric = ckpt.get("best_metric", self.best_metric)

        return {
            "epoch": int(ckpt["epoch"]),
            "best_metric": self.best_metric,
            "early_stopping_counter": int(ckpt.get("early_stopping_counter", 0)),
            "training_history": list(ckpt.get("training_history", [])),
            "feature_config": ckpt.get("feature_config", {}),
            "training_config": ckpt.get("training_config", {})
        }
