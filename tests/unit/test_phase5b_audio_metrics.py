"""
TRUTHNET Phase 5B — Unit Tests for Audio Metrics & EER Calculation
"""

import numpy as np
import pytest

from ml.audio_forensics.audio_metrics import compute_eer, compute_audio_metrics


def test_eer_perfect_and_overlapping_scores():
    # Perfect separation: BONAFIDE=0 scores low, SPOOF=1 scores high -> EER = 0.0
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_scores_perfect = np.array([0.05, 0.1, 0.2, 0.85, 0.9, 0.95])
    eer_perf = compute_eer(y_true, y_scores_perfect)
    assert eer_perf["status"] == "available"
    assert eer_perf["eer"] == pytest.approx(0.0, abs=1e-4)

    # Identical distributions -> EER ~ 0.5
    y_scores_overlap = np.array([0.1, 0.5, 0.9, 0.1, 0.5, 0.9])
    eer_ov = compute_eer(y_true, y_scores_overlap)
    assert eer_ov["status"] == "available"
    assert 0.3 <= eer_ov["eer"] <= 0.7
    assert eer_ov["eer_threshold"] is not None


def test_audio_metrics_full_and_single_class():
    y_true = np.array([0, 0, 1, 1])
    probs = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.1, 0.9]
    ])
    m = compute_audio_metrics(y_true, probs)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1_score"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["eer"] == pytest.approx(0.0, abs=1e-4)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}

    # Single class -> ROC-AUC and EER explicitly unavailable
    y_single = np.array([0, 0, 0])
    p_single = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])
    m_single = compute_audio_metrics(y_single, p_single)
    assert m_single["roc_auc"] is None
    assert m_single["eer"] is None
    assert m_single["eer_status"] == "unavailable"


def test_audio_metrics_edge_errors():
    with pytest.raises(ValueError):
        compute_audio_metrics(np.array([]), np.array([]))

    with pytest.raises(ValueError):
        compute_audio_metrics(np.array([0, 1]), np.array([[0.5, float("nan")], [0.2, 0.8]]))

    with pytest.raises(ValueError):
        compute_audio_metrics(np.array([0, 2]), np.array([[0.9, 0.1], [0.1, 0.9]]))
