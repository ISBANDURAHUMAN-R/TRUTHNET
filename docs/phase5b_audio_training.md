# TRUTHNET Phase 5B — Audio Training & Dataset Validation

## 1. Architecture & Configuration
- **Model**: `LogMelAudioCNN` (`BONAFIDE = 0`, `SPOOF = 1`), accepting `(B, 1, 80, T)` normalized Log-Mel spectrograms and outputting raw 2-class logits.
- **Training Engine** (`ml/audio_forensics/audio_training_engine.py`): `AudioTrainingEngine` with `AdamW` (default `lr=0.0005`, `weight_decay=0.0001`), `CrossEntropyLoss`, `ReduceLROnPlateau` / `CosineAnnealingLR`, gradient clipping (`1.0`), early stopping, and JSON/CSV history persistence (`history.json`, `history.csv`, `training_summary.json`).
- **Config** (`experiments/configs/audio_cnn.yaml`): Validated against allowed top-level sections (`model`, `features`, `dataset`, `training`, `early_stopping`, `checkpointing`).

## 2. Speaker-Disjoint & Label Validation (`audio_dataset_validator.py`)
`validate_audio_manifest()` checks:
- Valid splits (`train`, `val`, `test`) and valid labels (`0` / `1`).
- File existence and SHA-256 duplicate overlap across splits.
- Speaker identity disjointness across `train`, `val`, and `test`. When `strict_speaker_disjoint=True` and speaker overlaps or missing speaker IDs occur, training refuses to start.

## 3. CLI Usage
```bash
# Validate manifest only
python scripts/train_audio_classifier.py --manifest data/manifests/audio_manifest.json --config experiments/configs/audio_cnn.yaml --validate-only

# Train
python scripts/train_audio_classifier.py --manifest data/manifests/audio_manifest.json --config experiments/configs/audio_cnn.yaml --output ml/checkpoints/audio_classifier --device cpu

# Resume
python scripts/train_audio_classifier.py --manifest data/manifests/audio_manifest.json --config experiments/configs/audio_cnn.yaml --output ml/checkpoints/audio_classifier --resume
```
