# TRUTHNET Phase 2 — Controlled Training Engine Guide

## 1. Baseline Training Parameters & Hyperparameters
The default configuration file is located at `experiments/configs/efficientnet_b0.yaml`:

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Model** | `efficientnet_b0` | Pretrained transfer learning backbone |
| **Input Resolution** | $224 \times 224$ | Normalized image input |
| **Batch Size** | 16 | Scaled for memory safety on CPU/edge |
| **Epochs** | 20 | Maximum training iterations |
| **Optimizer** | `AdamW` | Adam with decoupled weight decay |
| **Learning Rate** | $1 \times 10^{-4}$ | Standard fine-tuning rate |
| **Weight Decay** | $1 \times 10^{-4}$ | $L_2$ regularization parameter |
| **Loss Criterion** | `CrossEntropyLoss` | Binary cross-entropy on raw logits |
| **LR Scheduler** | `ReduceLROnPlateau` | Factor 0.5, patience 2 epochs |
| **Early Stopping** | 5 epochs | Monitors `val_loss` (minimization) |
| **Gradient Clipping** | 1.0 | Clips maximum parameter norm |
| **Random Seed** | 42 | Deterministic execution |

---

## 2. CLI Execution Instructions

### Launch Training from Configuration
```bash
python -m ml.training.train_image_classifier --config experiments/configs/efficientnet_b0.yaml
```

### Override Manifest or Epochs via CLI
```bash
python -m ml.training.train_image_classifier \
    --config experiments/configs/efficientnet_b0.yaml \
    --manifest data/manifests/custom_manifest.json \
    --epochs 30
```

### Resume Training from Interrupted Checkpoint
```bash
python -m ml.training.resume_training \
    --checkpoint ml/checkpoints/image_classifier/efficientnet_b0/latest.pt
```
Restores:
- Model parameters
- Optimizer momentum & variance states
- Learning-rate scheduler states
- PyTorch and NumPy random number generators
- Resumes at `epoch + 1` seamlessly.
