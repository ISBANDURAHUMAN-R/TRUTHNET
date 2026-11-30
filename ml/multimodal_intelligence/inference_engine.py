"""
TRUTHNET Phase 7F — Multimodal Inference Engine
Loads validated multimodal checkpoints, applies training-only normalizers and
validated temperature scaling, and computes uncertainty.
Refuses to emit learned predictions when no trained checkpoint is provided.
"""

from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F

from ml.multimodal_intelligence.schemas import MultimodalFeatureBundle
from ml.multimodal_intelligence.feature_encoder import MultimodalFeatureEncoder
from ml.multimodal_intelligence.feature_normalizer import TrainingOnlyFeatureNormalizer
from ml.multimodal_intelligence.checkpoint_manager import MultimodalCheckpointManager, MultimodalCheckpointError
from ml.multimodal_intelligence.training_engine import build_multimodal_model
from ml.multimodal_intelligence.calibration import TemperatureScaler
from ml.multimodal_intelligence.uncertainty_estimator import UncertaintyEstimator


class MultimodalInferenceEngine:
    """Honest multimodal inference engine with explicit untrained-checkpoint handling."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu"
        )
        self.model = None
        self.ckpt_meta: Dict[str, Any] = {}
        self.normalizers: Dict[str, TrainingOnlyFeatureNormalizer] = {}
        self.scaler = TemperatureScaler()
        self.model_available = False
        self.unavailable_reason: Optional[str] = None

        self._initialize()

    def _initialize(self) -> None:
        if not self.checkpoint_path:
            self.unavailable_reason = "No multimodal checkpoint provided; forensic evidence summary only."
            return
        try:
            ckpt = MultimodalCheckpointManager.load_checkpoint(
                self.checkpoint_path, require_trained=True, map_location=str(self.device)
            )
            model = build_multimodal_model(ckpt["model_architecture"]).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.model = model
            self.ckpt_meta = ckpt
            for mod, st in (ckpt.get("normalizers") or {}).items():
                self.normalizers[mod] = TrainingOnlyFeatureNormalizer().load_state_dict(st)
            if ckpt.get("calibration"):
                self.scaler.load_meta(ckpt["calibration"])
            self.model_available = True
        except MultimodalCheckpointError as e:
            self.unavailable_reason = str(e)
        except Exception as e:
            self.unavailable_reason = f"Failed to initialize multimodal model: {e}"

    def prepare_batch(self, bundle: MultimodalFeatureBundle, max_video_frames: int = 64) -> Dict[str, Any]:
        encoded = MultimodalFeatureEncoder.encode_bundle(bundle, max_video_frames=max_video_frames)
        for mod, norm in self.normalizers.items():
            if norm.fitted:
                feat_2d = encoded["features"][mod][None, :]
                mask_2d = encoded["feature_masks"][mod][None, :]
                normed, out_mask = norm.transform(feat_2d, valid_mask=mask_2d)
                encoded["features"][mod] = normed[0]
                encoded["feature_masks"][mod] = out_mask[0]
        return MultimodalFeatureEncoder.to_torch_batch([encoded], device=str(self.device))

    @torch.no_grad()
    def predict_bundle(self, bundle: MultimodalFeatureBundle, max_video_frames: int = 64) -> Dict[str, Any]:
        if not self.model_available or self.model is None:
            return {
                "inference_status": "unavailable_untrained_model",
                "reason": self.unavailable_reason,
                "probabilities": None,
                "raw_logits": None,
                "uncertainty": None,
                "calibrated": False,
                "model_architecture": None,
            }

        batch = self.prepare_batch(bundle, max_video_frames=max_video_frames)
        out = self.model(
            features=batch["features"],
            modality_mask=batch["modality_mask"],
            temporal_seq=batch["temporal"]["sequence"],
            temporal_timestamps=batch["temporal"]["timestamps"],
            temporal_mask=batch["temporal"]["valid_mask"],
        )

        if not bool(out["is_available"][0].item()):
            return {
                "inference_status": "unavailable_no_modalities",
                "reason": "All modalities are unavailable or not provided.",
                "probabilities": None,
                "raw_logits": None,
                "uncertainty": None,
                "calibrated": False,
                "model_architecture": self.ckpt_meta.get("model_architecture", {}).get("architecture"),
            }

        raw_logits = out["logits"]
        scaled_logits = self.scaler(raw_logits) if self.scaler.fitted else raw_logits
        unc = UncertaintyEstimator.from_logits(scaled_logits, temperature=1.0)
        probs = unc["probabilities"][0]

        return {
            "inference_status": "success",
            "reason": None,
            "probabilities": {
                "authentic": round(float(probs[0].item()), 6),
                "manipulated": round(float(probs[1].item()), 6),
            },
            "raw_logits": [round(float(x), 6) for x in raw_logits[0].tolist()],
            "uncertainty": {
                "entropy": round(float(unc["entropy"][0].item()), 6),
                "normalized_entropy": round(float(unc["normalized_entropy"][0].item()), 6),
                "max_probability": round(float(unc["max_probability"][0].item()), 6),
                "confidence_margin": round(float(unc["confidence_margin"][0].item()), 6),
            },
            "calibrated": self.scaler.fitted,
            "temperature": self.scaler.temperature,
            "model_architecture": self.ckpt_meta.get("model_architecture", {}).get("architecture"),
            "batch": batch,
        }
