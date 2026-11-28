# TRUTHNET Phase 5 — Audio Deepfake Model & Dataset Guide

## 1. Baseline Architecture (`audio_classifier.py`, `model_factory.py`)
- **Model**: `LogMelAudioCNN` — lightweight 3-block 2D CNN (`1 -> 16 -> 32 -> 64` channels + `AdaptiveAvgPool2d(1, 1)` + `Dropout(0.3)` + `Linear(64, 2)`).
- **Task Labels**: `BONAFIDE = 0`, `SPOOF = 1`. Outputs raw 2-class logits.
- **Rationale**: Compact CPU-compatible baseline over 80-band Log-Mel spectrograms supporting variable segment lengths.

## 2. Dataset Support (`audio_dataset.py`)
Compatible with Phase 1 `DatasetManifest` (`ModalityType.AUDIO`) for speaker-disjoint splits on:
- **ASVspoof 2019 / 2021** (Logical & Physical Access bonafide vs. TTS/VC spoofed speech)
- **WaveFake** (multi-vocoder synthetic speech)
- **FakeAVCeleb** (audio subset, subject to dataset license)

## 3. Honest Inference Policy (`inference_engine.py`)
If no trained checkpoint is supplied, or if a checkpoint is marked `trained=False`, `AudioInferenceEngine` returns `"inference_status": "unavailable_untrained_model"` and `probabilities: null`. Synthetic speech detection is **not** claimed until trained and evaluated on a real dataset.
