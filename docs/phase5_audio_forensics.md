# TRUTHNET Phase 5 — Audio Deepfake Detection & Acoustic Forensics

## 1. Architecture & Baseline Preservation
Phase 5 (`ml/audio_forensics/` and `scripts/analyze_audio.py`) operates independently alongside Phases 1–4. It reuses `AudioPreprocessor.compute_sha256` and `_build_mel_filterbank` from Phase 1 without altering any Phase 1–4 module.

### Core Modules
- `audio_validator.py`, `audio_loader.py`, `audio_metadata.py`: Validates paths/extensions/sizes, decodes PCM WAV natively via Python `wave` (with optional `soundfile` support for FLAC/OGG/MP3 if installed), and extracts sample rate, channels, duration, bit depth, codec, and SHA-256.
- `audio_preprocessor.py`: Preserves original metadata while producing a 16 kHz mono float32 signal (`scipy.signal.resample`), measuring DC offset without applying destructive denoising.
- `audio_segmenter.py`: Supports `fixed`, `overlap`, `energy_vad`, and `time_range` segmentation with exact sample indices and timestamps.
- `audio_quality.py`: Measures RMS, peak, clipping ratio, silence ratio, DC offset, crest factor (dB), ZCR, spectral flatness, and stereo channel imbalance (`usable`, `low_quality`, `unusable`, `decode_error`).
- `evidence_aggregator.py` & `report_generator.py`: Summarizes segment counts, acoustic statistics, optional model predictions, and computes a non-circular `report_sha256`.

---

## 2. CLI Usage
```bash
python scripts/analyze_audio.py \
  --input data/audio/sample.wav \
  --output reports/audio_analysis \
  --segment-duration 3.0 \
  --device cpu \
  --pretty-json
```
