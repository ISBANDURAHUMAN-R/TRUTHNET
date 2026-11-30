import numpy as np
import torch
import pytest

from ml.multimodal_intelligence.calibration import (
    TemperatureScaler,
    CalibrationError,
    compute_brier_score,
    compute_expected_calibration_error,
)


def test_temperature_scaling_split_guard_and_calibration_metrics():
    logits = torch.tensor([[3.0, 0.1], [0.2, 2.8], [2.5, 0.4], [0.1, 3.2]], dtype=torch.float32)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    scaler = TemperatureScaler()
    with pytest.raises(CalibrationError):
        scaler.fit(logits, labels, split_name="test")

    res = scaler.fit(logits, labels, split_name="validation")
    assert res["fitted"] is True
    assert scaler.temperature > 0.0

    probs = torch.softmax(scaler(logits), dim=-1).detach().numpy()
    ece = compute_expected_calibration_error(probs, labels.numpy(), n_bins=5)
    brier = compute_brier_score(probs, labels.numpy(), positive_class=1)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 1.0
