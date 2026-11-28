# TRUTHNET Phase 2 — Evaluation & Inference Service Guide

## 1. Test Split Evaluation CLI
Evaluates a selected model checkpoint strictly on held-out test data after all model selection is finalized:

```bash
python -m ml.evaluation.evaluate_image_classifier \
    --checkpoint ml/checkpoints/image_classifier/efficientnet_b0/best.pt \
    --manifest data/manifests/benchmark_manifest.json \
    --split test \
    --output-dir experiments/results/eval_test_run
```

Outputs generated:
- `metrics.json`: Global Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix.
- `predictions.csv`: Per-sample predictions with `actual_label`, `predicted_label`, `real_prob`, and `fake_prob`.

---

## 2. Real-Time Inference Service
The `ImageInferenceService` loads weights once, disables gradients (`torch.no_grad()`), and runs evaluation transforms:

```python
from ml.inference.predict_image import ImageInferenceService

service = ImageInferenceService(checkpoint_path="ml/checkpoints/image_classifier/efficientnet_b0/best.pt")
result = service.predict_image("path/to/facial_sample.jpg")

print(result)
```

### JSON Response Schema
```json
{
  "source": "path/to/facial_sample.jpg",
  "predicted_class": "FAKE",
  "predicted_class_id": 1,
  "probabilities": {
    "real": 0.0842,
    "fake": 0.9158
  },
  "raw_logits": [-1.2054, 1.1820],
  "inference_duration_ms": 18.4,
  "model_version": "efficientnet_b0",
  "checkpoint_epoch": 12
}
```

### Standalone Prediction CLI
```bash
python -m ml.inference.predict_image \
    --checkpoint ml/checkpoints/image_classifier/efficientnet_b0/best.pt \
    --image path/to/sample.jpg
```
