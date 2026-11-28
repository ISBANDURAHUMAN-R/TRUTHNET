# TRUTHNET Phase 4 — Video Deepfake Detection & Forensics Architecture

## 1. Overview & Baseline Preservation
Phase 4 (`ml/video_forensics/` and `scripts/analyze_video.py`) implements a streaming video-forensics pipeline built externally over:
- **Phase 1** (`05237b5`): Reuses `VideoPreprocessor.compute_sha256` without modifying Phase 1.
- **Phase 2** (`0b9aec8`): Reuses `ImageInferenceService` (loaded **once** per video session) for frame-level binary classification (`REAL = 0`, `FAKE = 1`). **EfficientNet-B0 is an image classifier applied to sampled frames, not a dedicated trained video deepfake model.**
- **Phase 3** (`140b71b`): Reuses `FacialForensicAnalyzer` on selected usable frames (`face_analysis_interval`) for landmarks, boundary/FFT/texture cues, and Grad-CAM attention.

---

## 2. Pipeline Architecture
1. **Ingestion & Validation** (`video_loader.py`, `video_metadata.py`): Validates `.mp4`, `.avi`, `.mov`, `.mkv` containers via OpenCV streaming, extracts resolution/FPS/frame count/duration/codec/SHA-256, and optionally cross-checks `ffprobe` if installed. Unavailable fields (such as `pixel_format` when `ffprobe` is absent) are explicitly recorded as `None`.
2. **Controlled Frame Sampling** (`frame_sampler.py`): Supports `uniform`, `fixed_count`, and `time_range` sampling with `max_frames` protection, traceable `frame_id` (`frame_000001`), original `frame_index`, `timestamp_seconds`, and consecutive grayscale MAD duplicate detection (`duplicate_mad_threshold`).
3. **Frame Quality Assessment** (`frame_quality.py`): Assigns `usable`, `low_quality`, `unusable`, or `decode_error` using Laplacian blur, brightness, contrast, and resolution checks. Skipped frames remain visible in the JSON report.
4. **Frame Analysis** (`frame_analyzer.py`): Runs Phase 2 inference on usable non-duplicate frames, runs `face_detector` for tracking, and runs Phase 3 facial forensics periodically. Releases full-resolution `rgb_array` buffers immediately after each frame to keep RAM bounded on 8 GB CPU hosts.
5. **Tracking, Temporal & Aggregation** (`face_tracking.py`, `temporal_analysis.py`, `anomaly_detection.py`, `video_aggregator.py`): Summarizes trajectories and descriptive statistics without collapsing outputs into an uncalibrated video verdict.
6. **Visualizations & JSON Report** (`visualization.py`, `report_generator.py`): Generates PNG charts via OpenCV (zero Matplotlib dependency) and computes a non-circular `report_sha256` over canonical JSON excluding the `integrity` block.

---

## 3. CLI Usage
```bash
python scripts/analyze_video.py \
  --input data/videos/sample.mp4 \
  --checkpoint ml/checkpoints/image_classifier/efficientnet_b0/best.pt \
  --output reports/video_analysis \
  --sampling-method uniform \
  --sampling-interval 1.0 \
  --max-frames 120 \
  --face-analysis-interval 3 \
  --device cpu \
  --pretty-json
```
