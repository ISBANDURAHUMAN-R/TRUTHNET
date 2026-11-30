"""
TRUTHNET Phase 7D — Probability Calibration
Implements Temperature Scaling (validation-split only), Expected Calibration Error (ECE),
Brier score, and reliability diagram binning.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibrationError(ValueError):
    """Raised when calibration is attempted on test data or invalid inputs."""


def compute_brier_score(probs: np.ndarray, labels: np.ndarray, positive_class: int = 1) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim == 2:
        p = p[:, positive_class]
    if p.shape[0] == 0 or p.shape[0] != y.shape[0]:
        raise CalibrationError("probs and labels must be non-empty and have matching lengths.")
    y_bin = (y == positive_class).astype(np.float64)
    return float(np.mean((p - y_bin) ** 2))


def compute_reliability_diagram_bins(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, Any]]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim == 2:
        confidences = np.max(p, axis=1)
        preds = np.argmax(p, axis=1)
        accuracies = (preds == y).astype(np.float64)
    else:
        confidences = np.where(p >= 0.5, p, 1.0 - p)
        preds = (p >= 0.5).astype(np.int64)
        accuracies = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
        else:
            avg_conf = None
            avg_acc = None
        bins.append({
            "bin_lower": round(float(lo), 4),
            "bin_upper": round(float(hi), 4),
            "count": count,
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
        })
    return bins


def compute_expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    bins = compute_reliability_diagram_bins(probs, labels, n_bins=n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        raise CalibrationError("Cannot compute ECE on empty sample set.")
    ece = 0.0
    for b in bins:
        if b["count"] > 0 and b["avg_confidence"] is not None and b["avg_accuracy"] is not None:
            ece += (b["count"] / total) * abs(b["avg_accuracy"] - b["avg_confidence"])
    return float(ece)


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted strictly on validation logits."""

    def __init__(self, initial_temperature: float = 1.0):
        super().__init__()
        if initial_temperature <= 0:
            raise CalibrationError("Initial temperature must be > 0.")
        self.log_temp = nn.Parameter(torch.tensor([float(np.log(initial_temperature))], dtype=torch.float32))
        self.fitted = False
        self.fitted_split: Optional[str] = None

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).clamp(min=1e-3, max=100.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temp).clamp(min=1e-3, max=100.0)
        return logits / temp

    def fit(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        split_name: str = "validation",
        max_iter: int = 50,
    ) -> Dict[str, Any]:
        if split_name.lower() in ("test", "held_out_test"):
            raise CalibrationError("Refusing to fit temperature scaling on test data.")
        if val_logits.ndim != 2 or val_logits.shape[0] == 0:
            raise CalibrationError("val_logits must be a non-empty 2D tensor (N, C).")
        if val_logits.shape[0] != val_labels.shape[0]:
            raise CalibrationError("val_logits and val_labels must have matching batch length.")

        nll_criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            nll_before = float(nll_criterion(val_logits, val_labels.long()).item())

        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(val_logits), val_labels.long())
            loss.backward()
            return loss

        optimizer.step(_closure)
        with torch.no_grad():
            nll_after = float(nll_criterion(self.forward(val_logits), val_labels.long()).item())

        self.fitted = True
        self.fitted_split = split_name
        return {
            "fitted": True,
            "fitted_split": split_name,
            "temperature": round(self.temperature, 6),
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
        }

    def state_dict_meta(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "fitted": self.fitted,
            "fitted_split": self.fitted_split,
        }

    def load_meta(self, meta: Dict[str, Any]) -> "TemperatureScaler":
        t = float(meta.get("temperature", 1.0))
        with torch.no_grad():
            self.log_temp.fill_(float(np.log(max(1e-3, t))))
        self.fitted = bool(meta.get("fitted", False))
        self.fitted_split = meta.get("fitted_split")
        return self
