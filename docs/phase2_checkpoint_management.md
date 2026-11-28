# TRUTHNET Phase 2 — Checkpoint Management Specification

## 1. Directory Structure
Checkpoints are organized hierarchically outside Git source control:
```text
ml/
└── checkpoints/
    └── image_classifier/
        └── efficientnet_b0/
            ├── best.pt         # Model parameters at lowest validation loss
            ├── latest.pt       # Checkpoint at end of most recent epoch
            └── metadata.json   # Machine-readable training record
```

---

## 2. Atomic Writing Mechanism
To prevent corrupted or half-written weights during unexpected power loss or process termination, `CheckpointManager` implements atomic filesystem updates:
```python
temp_path = checkpoint_path + ".tmp"
torch.save(checkpoint_data, temp_path)
os.replace(temp_path, checkpoint_path)  # Atomic rename on Windows/POSIX
```

---

## 3. Checkpoint Payload Schema
Each `.pt` file preserves full training context:
```python
{
    "epoch": int,
    "model_architecture": dict,      # Name, num_classes, dropout, input_resolution
    "model_state_dict": OrderedDict, # Weights and biases
    "optimizer_state_dict": dict,    # Parameter groups, Adam momentum/variance
    "scheduler_state_dict": dict,    # Step counters, current LR schedule
    "scaler_state_dict": dict,       # Mixed-precision scale factor (if CUDA)
    "early_stopping_counter": int,   # Epochs elapsed without improvement
    "metrics": dict,                 # val_loss, val_f1, val_accuracy, etc.
    "config": dict,                  # Full hyperparameter configuration
    "best_metric": float,            # Best recorded validation score
    "torch_rng_state": Tensor,       # PyTorch RNG buffer
    "numpy_rng_state": tuple         # NumPy Mersenne Twister RNG state
}
```
