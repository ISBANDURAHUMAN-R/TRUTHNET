"""
TRUTHNET Phase 7F — Multimodal Checkpoint Manager
Atomic checkpoint writes, full reproducibility metadata, architecture compatibility validation,
and strict rejection of untrained checkpoints.
"""

import os
import tempfile
import sys
from typing import Dict, Any, Optional
import torch
import torch.nn as nn


class MultimodalCheckpointError(ValueError):
    """Raised when loading a missing, untrained, or incompatible multimodal checkpoint."""


class MultimodalCheckpointManager:
    """Manages saving and validated loading of TRUTHNET Phase 7 multimodal checkpoints."""

    @staticmethod
    def save_checkpoint(
        path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        epoch: int,
        best_metric: float,
        arch_config: Dict[str, Any],
        feature_dims: Dict[str, int],
        normalizers_state: Dict[str, Any],
        manifest_hash: Optional[str],
        training_config: Dict[str, Any],
        calibration_meta: Optional[Dict[str, Any]] = None,
        trained: bool = True,
    ) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "trained": bool(trained),
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "class_mapping": {"AUTHENTIC": 0, "MANIPULATED": 1},
            "model_architecture": arch_config,
            "feature_dims": feature_dims,
            "normalizers": normalizers_state,
            "modality_configuration": list(feature_dims.keys()),
            "dataset_manifest_hash": manifest_hash,
            "calibration": calibration_meta or {"fitted": False, "temperature": 1.0},
            "training_configuration": training_config,
            "software_version": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "truthnet_phase": "7",
            },
            "rng_state": {
                "torch": torch.get_rng_state(),
            },
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        }

        # Atomic write via temporary file in same directory
        target_dir = os.path.dirname(os.path.abspath(path))
        fd, tmp_path = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=target_dir)
        os.close(fd)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        return path

    @staticmethod
    def load_checkpoint(
        path: str,
        model: Optional[nn.Module] = None,
        expected_architecture: Optional[str] = None,
        expected_feature_dims: Optional[Dict[str, int]] = None,
        require_trained: bool = True,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        if not path or not os.path.exists(path):
            raise MultimodalCheckpointError(f"Checkpoint not found: {path}")

        try:
            ckpt = torch.load(path, map_location=map_location, weights_only=False)
        except Exception as e:
            raise MultimodalCheckpointError(f"Failed to read checkpoint '{path}': {e}")

        if require_trained and ckpt.get("trained") is not True:
            raise MultimodalCheckpointError("Checkpoint is not marked trained=True; refusing to use as trained model.")

        arch = ckpt.get("model_architecture", {})
        if expected_architecture and arch.get("architecture") != expected_architecture:
            raise MultimodalCheckpointError(
                f"Architecture mismatch: checkpoint has '{arch.get('architecture')}', expected '{expected_architecture}'."
            )

        if expected_feature_dims and ckpt.get("feature_dims") != expected_feature_dims:
            raise MultimodalCheckpointError(
                f"Feature dimension mismatch: checkpoint has {ckpt.get('feature_dims')}, expected {expected_feature_dims}."
            )

        if model is not None:
            try:
                model.load_state_dict(ckpt["model_state_dict"])
            except Exception as e:
                raise MultimodalCheckpointError(f"Incompatible model state_dict: {e}")

        return ckpt
