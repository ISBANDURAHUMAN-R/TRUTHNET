# TRUTHNET Phase 7 — Evaluation Guide

## Held-Out Evaluation CLI
```bash
python scripts/evaluate_multimodal.py --checkpoint path/to/best_multimodal.pt --manifest path/to/manifest.json --split test --output experiments/eval_test
```

## Metrics & Safeguards
- Computes Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, Brier Score, and Expected Calibration Error (ECE).
- Exports `eval_<split>.json` and `predictions_<split>.csv` plus per-dataset breakdowns.
- Refuses to label `train` split evaluation as held-out evaluation.
- Marks ROC-AUC / PR-AUC as `null` when a split contains only a single class.
