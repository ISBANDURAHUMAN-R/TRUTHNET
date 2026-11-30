"""
TRUTHNET Phase 7D — Uncertainty Estimator
Computes predictive entropy, normalized entropy, max softmax probability, margin,
and optional Monte Carlo Dropout uncertainty. Keeps uncertainty distinct from probability.
"""

from typing import Dict, Any, Callable, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyEstimator:
    """Computes aleatoric/epistemic uncertainty indicators from logits or MC Dropout."""

    @staticmethod
    def from_probabilities(probs: torch.Tensor, eps: float = 1e-12) -> Dict[str, torch.Tensor]:
        """
        Args:
            probs: (B, C) probability tensor summing to 1 along dim=-1.
        """
        p = probs.clamp(min=eps, max=1.0)
        p = p / p.sum(dim=-1, keepdim=True)
        entropy = -(p * torch.log(p)).sum(dim=-1)
        num_classes = p.shape[-1]
        max_ent = math.log(max(2, num_classes))
        norm_entropy = (entropy / max_ent).clamp(0.0, 1.0)

        sorted_p, _ = torch.sort(p, dim=-1, descending=True)
        max_prob = sorted_p[:, 0]
        margin = sorted_p[:, 0] - sorted_p[:, 1] if num_classes >= 2 else sorted_p[:, 0]

        return {
            "entropy": entropy,
            "normalized_entropy": norm_entropy,
            "max_probability": max_prob,
            "confidence_margin": margin,
        }

    @classmethod
    def from_logits(cls, logits: torch.Tensor, temperature: float = 1.0) -> Dict[str, Any]:
        if temperature <= 0:
            raise ValueError(f"Temperature must be > 0, got {temperature}.")
        probs = F.softmax(logits / temperature, dim=-1)
        metrics = cls.from_probabilities(probs)
        return {"probabilities": probs, **metrics}

    @classmethod
    @torch.no_grad()
    def mc_dropout_predict(
        cls,
        model: nn.Module,
        forward_fn: Callable[[nn.Module], Dict[str, Any]],
        num_samples: int = 10,
    ) -> Dict[str, Any]:
        """
        Runs T stochastic forward passes with Dropout layers in train() mode
        (while keeping BatchNorm/LayerNorm in eval() mode) to estimate epistemic variance.
        """
        if num_samples < 2:
            raise ValueError("num_samples must be >= 2 for MC Dropout.")

        was_training = model.training
        model.eval()
        dropout_layers = [m for m in model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d))]
        for d in dropout_layers:
            d.train()

        prob_samples = []
        try:
            for _ in range(num_samples):
                out = forward_fn(model)
                probs = F.softmax(out["logits"], dim=-1)
                prob_samples.append(probs)
        finally:
            model.train(was_training)

        stacked = torch.stack(prob_samples, dim=0)  # (T, B, C)
        mean_probs = stacked.mean(dim=0)
        epistemic_std = stacked.std(dim=0).mean(dim=-1)  # (B,)
        base = cls.from_probabilities(mean_probs)
        return {
            "mean_probabilities": mean_probs,
            "epistemic_std": epistemic_std,
            "mc_samples": num_samples,
            "has_dropout_layers": len(dropout_layers) > 0,
            **base,
        }
