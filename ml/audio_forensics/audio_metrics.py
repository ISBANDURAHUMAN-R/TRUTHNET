"""
TRUTHNET Phase 5B — Audio Evaluation Metrics & Equal Error Rate (EER)
Computes Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix,
and Equal Error Rate (EER) with linear interpolation over ROC curves.
Positive class: SPOOF = 1; Negative class: BONAFIDE = 0.
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

from ml.evaluation.metrics import compute_forensic_metrics


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Dict[str, Any]:
    """
    Computes Equal Error Rate (EER) where FPR == FNR (1 - TPR) on the ROC curve
    using continuous spoof scores (positive class = 1 / SPOOF).
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores, dtype=float)

    if len(y_true) == 0:
        return {
            "status": "unavailable",
            "reason": "Empty evaluation array.",
            "eer": None,
            "eer_threshold": None,
            "fpr_at_eer": None,
            "fnr_at_eer": None
        }

    if not np.all(np.isfinite(y_scores)):
        raise ValueError("Spoof scores contain non-finite (NaN or Inf) values.")

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return {
            "status": "unavailable",
            "reason": f"Only 1 class present in ground truth ({unique_classes.tolist()}); EER undefined.",
            "eer": None,
            "eer_threshold": None,
            "fpr_at_eer": None,
            "fnr_at_eer": None
        }

    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    # Interpolate FPR(x) and FNR(x) to locate exact crossing point
    try:
        eer = float(brentq(lambda x: x - interp1d(fpr, tpr)(x) + 1.0, 0.0, 1.0))
        # Closest threshold on discrete ROC grid
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        eer_thresh = float(thresholds[idx])
        if not np.isfinite(eer_thresh):
            eer_thresh = 0.5
        fpr_val = float(fpr[idx])
        fnr_val = float(fnr[idx])
    except Exception:
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        eer_thresh = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 0.5
        fpr_val = float(fpr[idx])
        fnr_val = float(fnr[idx])

    return {
        "status": "available",
        "reason": None,
        "eer": round(eer, 6),
        "eer_threshold": round(eer_thresh, 6),
        "fpr_at_eer": round(fpr_val, 6),
        "fnr_at_eer": round(fnr_val, 6)
    }


def compute_audio_metrics(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Computes comprehensive binary audio anti-spoofing metrics.
    Positive class = SPOOF (1), Negative class = BONAFIDE (0).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred_probs = np.asarray(y_pred_probs, dtype=float)

    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty dataset.")
    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("Invalid labels detected; expected only BONAFIDE (0) and SPOOF (1).")
    if not np.all(np.isfinite(y_pred_probs)):
        raise ValueError("Predicted probabilities contain NaN or Inf values.")

    spoof_scores = y_pred_probs[:, 1] if y_pred_probs.ndim == 2 else y_pred_probs

    base = compute_forensic_metrics(y_true=y_true, y_pred_probs=y_pred_probs, threshold=threshold)
    eer_res = compute_eer(y_true=y_true, y_scores=spoof_scores)

    bonafide_count = int(np.sum(y_true == 0))
    spoof_count = int(np.sum(y_true == 1))

    warnings = []
    if base["roc_auc"] is None:
        warnings.append(base["auc_status"])
    if eer_res["eer"] is None:
        warnings.append(eer_res["reason"])

    return {
        "sample_count": len(y_true),
        "class_distribution": {"BONAFIDE": bonafide_count, "SPOOF": spoof_count},
        "positive_class": "SPOOF (1)",
        "negative_class": "BONAFIDE (0)",
        "threshold": threshold,
        "accuracy": base["accuracy"],
        "precision": base["precision"],
        "recall": base["recall"],
        "f1_score": base["f1_score"],
        "roc_auc": base["roc_auc"],
        "pr_auc": base["pr_auc"],
        "eer": eer_res["eer"],
        "eer_threshold": eer_res["eer_threshold"],
        "fpr_at_eer": eer_res["fpr_at_eer"],
        "fnr_at_eer": eer_res["fnr_at_eer"],
        "eer_status": eer_res["status"],
        "auc_status": base["auc_status"],
        "confusion_matrix": base["confusion_matrix"],
        "warnings": warnings
    }
