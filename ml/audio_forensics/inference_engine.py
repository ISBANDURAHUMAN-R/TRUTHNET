"""
TRUTHNET Phase 5 — Audio Inference Engine
Loads trained audio checkpoints once and runs evaluation-mode segment inference.
CRITICAL RULE: If no valid trained checkpoint is provided, explicitly returns
'unavailable_untrained_model' and NEVER invents synthetic probabilities.
"""

import os
import hashlib
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F

from ml.audio_forensics.model_factory import AudioModelFactory


class AudioInferenceEngine:
    """Honest audio deepfake inference engine with explicit untrained/missing checkpoint handling."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu")
        self.model = None
        self.checkpoint_meta: Dict[str, Any] = {}
        self.checkpoint_sha256: Optional[str] = None
        self.model_available = False
        self.unavailable_reason: Optional[str] = None

        self._initialize_model()

    @staticmethod
    def _sha256(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _initialize_model(self):
        if not self.checkpoint_path:
            self.unavailable_reason = "No audio model checkpoint provided; acoustic feature analysis only."
            return
        if not os.path.exists(self.checkpoint_path):
            self.unavailable_reason = f"Audio checkpoint not found: {os.path.basename(self.checkpoint_path)}"
            return

        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except Exception as e:
            self.unavailable_reason = f"Failed to load audio checkpoint: {e}"
            return

        if ckpt.get("trained") is False:
            self.unavailable_reason = "Checkpoint explicitly marked untrained (trained=False); refusing to emit predictions."
            return

        arch_cfg = ckpt.get("model_architecture", {})
        model_name = arch_cfg.get("model_name", "logmel_cnn")
        try:
            model = AudioModelFactory.create(
                model_name,
                num_classes=arch_cfg.get("num_classes", 2),
                dropout_rate=arch_cfg.get("dropout_rate", 0.3),
                n_mels=arch_cfg.get("n_mels", 80)
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device)
            model.eval()
            self.model = model
            self.checkpoint_meta = ckpt
            self.checkpoint_sha256 = self._sha256(self.checkpoint_path)
            self.model_available = True
        except Exception as e:
            self.unavailable_reason = f"Incompatible audio checkpoint state_dict: {e}"

    @torch.no_grad()
    def predict_segment(self, log_mel: np.ndarray) -> Dict[str, Any]:
        if not self.model_available or self.model is None:
            return {
                "inference_status": "unavailable_untrained_model",
                "reason": self.unavailable_reason,
                "predicted_class": None,
                "predicted_class_id": None,
                "probabilities": None,
                "model_version": None,
                "checkpoint_sha256": None
            }

        mean = float(np.mean(log_mel))
        std = float(np.std(log_mel)) + 1e-6
        norm_mel = (log_mel - mean) / std
        tensor = torch.tensor(norm_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        pred_id = int(torch.argmax(probs).item())

        return {
            "inference_status": "success",
            "reason": None,
            "predicted_class": "SPOOF" if pred_id == 1 else "BONAFIDE",
            "predicted_class_id": pred_id,
            "probabilities": {
                "bonafide": round(float(probs[0].item()), 4),
                "spoof": round(float(probs[1].item()), 4)
            },
            "raw_logits": [round(float(v), 4) for v in logits.squeeze(0).tolist()],
            "model_version": self.checkpoint_meta.get("model_architecture", {}).get("model_name", "logmel_cnn"),
            "checkpoint_sha256": self.checkpoint_sha256
        }
