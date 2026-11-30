"""
TRUTHNET Phase 7E — Feature Attribution & Modality Ablation
Computes gradient x input, Integrated Gradients, and real-inference modality ablation.
Never fabricates attributions for unavailable modalities or claims causation.
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.multimodal_intelligence.missing_modality_handler import MissingModalityHandler


class FeatureAttributionEngine:
    """Gradient-based and Integrated Gradients attribution over multimodal feature dicts."""

    @staticmethod
    def gradient_x_input(
        model: nn.Module,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        target_class: int = 1,
        temporal_seq: Optional[torch.Tensor] = None,
        temporal_timestamps: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        was_training = model.training
        model.eval()
        try:
            grad_feats = {
                mod: tensor.detach().clone().requires_grad_(True)
                for mod, tensor in features.items()
            }
            out = model(
                features=grad_feats,
                modality_mask=modality_mask,
                temporal_seq=temporal_seq,
                temporal_timestamps=temporal_timestamps,
                temporal_mask=temporal_mask,
            )
            logits = out["logits"]
            score = logits[:, target_class].sum()
            model.zero_grad(set_to_none=True)
            score.backward()

            per_feature: Dict[str, list] = {}
            per_modality_l1: Dict[str, Optional[float]] = {}
            avail = modality_mask[0] > 0.5

            for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER):
                if not bool(avail[idx].item()):
                    per_feature[mod] = []
                    per_modality_l1[mod] = None
                    continue
                g = grad_feats[mod].grad
                if g is None:
                    attr = torch.zeros_like(grad_feats[mod])
                else:
                    attr = (g * grad_feats[mod]).detach()
                per_feature[mod] = attr.squeeze(0).tolist()
                per_modality_l1[mod] = round(float(attr.abs().sum().item()), 6)

            return {
                "method": "gradient_x_input",
                "target_class": target_class,
                "per_feature_attribution": per_feature,
                "per_modality_importance": per_modality_l1,
            }
        finally:
            model.train(was_training)

    @staticmethod
    def integrated_gradients(
        model: nn.Module,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        target_class: int = 1,
        steps: int = 12,
        temporal_seq: Optional[torch.Tensor] = None,
        temporal_timestamps: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if steps < 2:
            raise ValueError("Integrated Gradients requires steps >= 2.")
        was_training = model.training
        model.eval()
        try:
            accum_grads = {mod: torch.zeros_like(t) for mod, t in features.items()}
            alphas = torch.linspace(0.0, 1.0, steps, device=modality_mask.device)

            for alpha in alphas:
                scaled = {
                    mod: (t.detach() * alpha).requires_grad_(True)
                    for mod, t in features.items()
                }
                out = model(
                    features=scaled,
                    modality_mask=modality_mask,
                    temporal_seq=temporal_seq,
                    temporal_timestamps=temporal_timestamps,
                    temporal_mask=temporal_mask,
                )
                score = out["logits"][:, target_class].sum()
                model.zero_grad(set_to_none=True)
                score.backward()
                for mod in MissingModalityHandler.MODALITY_ORDER:
                    if scaled[mod].grad is not None:
                        accum_grads[mod] += scaled[mod].grad.detach()

            per_feature: Dict[str, list] = {}
            per_modality_l1: Dict[str, Optional[float]] = {}
            avail = modality_mask[0] > 0.5
            for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER):
                if not bool(avail[idx].item()):
                    per_feature[mod] = []
                    per_modality_l1[mod] = None
                    continue
                ig = features[mod].detach() * (accum_grads[mod] / float(steps))
                per_feature[mod] = ig.squeeze(0).tolist()
                per_modality_l1[mod] = round(float(ig.abs().sum().item()), 6)

            return {
                "method": "integrated_gradients",
                "steps": steps,
                "target_class": target_class,
                "per_feature_attribution": per_feature,
                "per_modality_importance": per_modality_l1,
            }
        finally:
            model.train(was_training)


class ModalityAblationAnalyzer:
    """Measures prediction sensitivity by running real inference with each available modality removed."""

    @staticmethod
    @torch.no_grad()
    def run_ablation(
        model: nn.Module,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        temporal_seq: Optional[torch.Tensor] = None,
        temporal_timestamps: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        was_training = model.training
        model.eval()
        try:
            base_out = model(
                features=features,
                modality_mask=modality_mask,
                temporal_seq=temporal_seq,
                temporal_timestamps=temporal_timestamps,
                temporal_mask=temporal_mask,
            )
            if not bool(base_out["is_available"][0].item()):
                return {"status": "unavailable", "baseline_prob_manipulated": None, "ablations": {}}

            base_prob = float(F.softmax(base_out["logits"], dim=-1)[0, 1].item())
            ablations: Dict[str, Any] = {}
            avail = modality_mask[0] > 0.5

            for idx, mod in enumerate(MissingModalityHandler.MODALITY_ORDER):
                if not bool(avail[idx].item()):
                    ablations[mod] = {"status": "unavailable", "delta_prob_manipulated": None}
                    continue
                abl_mask = modality_mask.clone()
                abl_mask[:, idx] = 0.0
                out_abl = model(
                    features=features,
                    modality_mask=abl_mask,
                    temporal_seq=temporal_seq,
                    temporal_timestamps=temporal_timestamps,
                    temporal_mask=temporal_mask,
                )
                if not bool(out_abl["is_available"][0].item()):
                    ablations[mod] = {
                        "status": "sole_available_modality",
                        "prob_without_modality": None,
                        "delta_prob_manipulated": None,
                    }
                else:
                    p_abl = float(F.softmax(out_abl["logits"], dim=-1)[0, 1].item())
                    ablations[mod] = {
                        "status": "evaluated",
                        "prob_without_modality": round(p_abl, 6),
                        "delta_prob_manipulated": round(base_prob - p_abl, 6),
                    }

            return {
                "status": "completed",
                "baseline_prob_manipulated": round(base_prob, 6),
                "ablations": ablations,
            }
        finally:
            model.train(was_training)
