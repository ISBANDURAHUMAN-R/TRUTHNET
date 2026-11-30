# TRUTHNET Phase 7 — Multimodal Intelligence Architecture

## Overview

Phase 7 introduces `ml/multimodal_intelligence/`, a modular research-oriented multimodal layer that integrates evidence from Phases 2–6 while strictly preserving earlier phases untouched.

## Phase 7A: Feature Representation & Adapters

### Modality State Machine (`modality_registry.py`, `schemas.py`)
Every modality tracks an explicit availability state:
- `image`, `video`, `audio`: `available | unavailable | not_provided | failed | untrained`
- `synchronization`: `available | unavailable | not_applicable`

Binary modality masks (`1.0` strictly for `available`, `0.0` otherwise) ensure that missing, failed, or untrained modalities never silently contribute to downstream fusion.

### Evidence Adapter (`evidence_adapter.py`)
Consumes actual outputs from:
- Phase 2 `ImageInferenceService` & Phase 3 `ForensicReportGenerator`
- Phase 4 `VideoReportGenerator` (including frame sequences, timestamps, and validity masks)
- Phase 5A/5B `AudioReportGenerator` (honestly distinguishing untrained audio classifiers from acoustic measurements)
- Phase 6 `AVReportGenerator` (cross-modal synchronization & landmark availability)

Neural predictions (`model_logits`, `model_probabilities`) are stored separately from signal-processing `forensic_measurements`, `quality_measurements`, and `FeatureMetadata` provenance.

### Modality Encoders
- `VisualFeatureEncoder` (`image_encoder.py`): Reuses `EfficientNetB0Classifier` backbone (1280-dim -> `embed_dim`) and validates Phase 2 checkpoints before loading.
- `AudioFeatureEncoder` (`audio_encoder.py`): Reuses `LogMelAudioCNN` backbone (64-dim -> `embed_dim`), validating `n_mels=80`, sample rate, and checkpoint `trained` flags.
- `VideoTemporalEncoder` (`temporal_encoder.py`): Configurable `gru` or `transformer` encoder over variable-length frame feature sequences with normalized timestamps and padding masks (safe against all-masked sequences).

### Training-Only Feature Normalization (`feature_normalizer.py`)
`TrainingOnlyFeatureNormalizer` computes per-feature `mean` and `std` strictly on valid training-split entries (`valid_mask == True`), guards constant features (`std <= eps` -> `1.0`), persists normalization state in checkpoints, and keeps masked-missing entries explicitly masked.
