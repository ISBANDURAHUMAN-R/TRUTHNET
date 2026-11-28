# TRUTHNET Phase 5B — Audio Evaluation & Equal Error Rate (EER)

## 1. Metrics & EER Mathematics (`audio_metrics.py`)
- **Positive Class**: `SPOOF = 1` (Negative Class: `BONAFIDE = 0`).
- **FPR**: Bonafide samples classified as Spoof; **FNR** ($1 - \text{TPR}$): Spoof samples classified as Bonafide.
- **Equal Error Rate (EER)**: Computed from continuous spoof probabilities using `sklearn.metrics.roc_curve` and linear interpolation (`scipy.optimize.brentq` / `scipy.interpolate.interp1d`) at the crossing point where $\text{FPR} = \text{FNR}$.
- **Single-Class Guard**: If only one class is present in `y_true`, `roc_auc` and `eer` are explicitly reported as `null` (`"status": "unavailable"`), never fabricated.

## 2. Held-Out Evaluation (`audio_evaluator.py`, `scripts/evaluate_audio_classifier.py`)
`AudioEvaluator` refuses evaluation on the `train` split and refuses untrained/incompatible checkpoints.
```bash
python scripts/evaluate_audio_classifier.py \
  --checkpoint ml/checkpoints/audio_classifier/best.pt \
  --manifest data/manifests/audio_manifest.json \
  --split test \
  --device cpu \
  --output reports/audio_evaluation \
  --pretty-json
```
Outputs: `metrics.json`, `predictions.csv`, `confusion_matrix.json`, `evaluation_summary.json`, plus `roc_curve.png` and `precision_recall_curve.png` when both classes exist.
