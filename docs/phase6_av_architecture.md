# TRUTHNET Phase 6 — Audio-Video Synchronization & Cross-Modal Architecture

## 1. Overview & Baseline Preservation
Phase 6 (`ml/av_forensics/` and `scripts/analyze_av_sync.py`) operates independently over Phases 1–5B without modifying any earlier phase.
- **Video Ingestion** (`av_video_loader.py`): Reuses Phase 4 `VideoLoader` and `VideoMetadataExtractor` with per-frame presentation timestamps (`CAP_PROP_POS_MSEC`).
- **Audio Extraction** (`av_audio_extractor.py`): Demuxes embedded audio via `ffmpeg` when installed, or loads an explicit separate `.wav` via `--audio`. When `ffmpeg` is absent, embedded audio returns `status: "unavailable"` cleanly without fabricating audio.
- **Master Timeline** (`timeline.py`): Unifies video and audio streams under a common time origin (`min(video_start_offset, audio_start_offset)`), tracks dropped frames and VFR discontinuities, and resamples signals to a configurable common temporal grid (default `25.0 Hz`).
- **Mouth Landmark Backend** (`mouth_landmarks.py`): Pluggable `BaseMouthLandmarkBackend`. When MediaPipe or another validated mouth-landmark model is absent, `UnavailableMouthLandmarkBackend` returns `mouth_landmarks_unavailable` — never substituting proportional face boxes.
- **Cross-Modal Evidence & Fusion** (`cross_modal_analyzer.py`, `evidence_fusion.py`): Preserves per-track provenance, missing modalities, and optional Phase 5B audio classifier status (`audio_model_unavailable` when untrained), emitting outcome categories: `no_significant_anomaly_observed`, `potential_sync_anomaly`, `insufficient_evidence`, or `analysis_unavailable`.

## 2. CLI Usage
```bash
python scripts/analyze_av_sync.py \
  --input data/videos/sample.mp4 \
  --audio data/audio/sample.wav \
  --output reports/av_analysis \
  --device cpu \
  --max-frames 120 \
  --window-duration 2.0 \
  --max-offset 1.0 \
  --pretty-json
```
