"""
TRUTHNET Forensic Evaluation Metrics Engine
Computes rigorous, globally aggregated classification metrics across real and fake classes.
Calculates Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix.
Handles missing classes safely without fabricating metrics.
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

def compute_forensic_metrics(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Computes global classification metrics on a dataset split.
    
    Args:
      y_true: 1D array of ground truth labels (0=REAL, 1=FAKE).
      y_pred_probs: 2D array of shape (N, 2), where col 0=P(REAL), col 1=P(FAKE).
      threshold: Decision threshold for positive (FAKE) class.
      
    Returns:
      Dictionary of metrics. If ROC-AUC / PR-AUC cannot be computed due to single-class
      ground truth, returns None with an explicit status indicator.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred_probs = np.asarray(y_pred_probs, dtype=float)

    if y_pred_probs.ndim == 1:
        # If single column of fake probabilities passed
        fake_probs = y_pred_probs
    elif y_pred_probs.shape[1] == 2:
        fake_probs = y_pred_probs[:, 1]
    else:
        raise ValueError(f"Unexpected probability shape: {y_pred_probs.shape}")

    # Binary class decisions based on threshold
    y_pred = (fake_probs >= threshold).astype(int)

    # 1. Standard global classification metrics (Positive class = FAKE = 1)
    acc = float(accuracy_score(y_true, y_pred))
    
    # zero_division=0 ensures we do not throw exceptions when no positive predictions occur
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))

    # 2. Confusion Matrix
    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cm_dict = {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    else:
        # Single class dataset
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        cm_dict = {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1])
        }

    # 3. ROC-AUC and PR-AUC (Requires both positive and negative samples in y_true)
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    auc_status = "OK"

    if len(unique_classes) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true, fake_probs))
            pr_auc = float(average_precision_score(y_true, fake_probs))
        except Exception as e:
            auc_status = f"Calculation error: {e}"
    else:
        auc_status = f"Only 1 class present in ground truth ({unique_classes[0]}). ROC/PR-AUC undefined."

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "auc_status": auc_status,
        "threshold": threshold,
        "confusion_matrix": cm_dict,
        "sample_count": len(y_true)
    }
