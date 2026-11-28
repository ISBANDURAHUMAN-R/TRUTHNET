# TRUTHNET Phase 6 — Software Validation Report

## 1. Milestone Status
- **PHASE 6 COMPLETE — SOFTWARE VERIFIED**
- **EMPIRICALLY EVALUATED**: **Pending** — requires benchmark evaluation on real multimodal datasets (e.g., FakeAVCeleb) with an installed mouth-landmark backend (MediaPipe Face Mesh) and FFmpeg.

## 2. Full Regression Results
- **Command**: `python -m pytest tests/ -v`
- **Host**: Windows 10 Pro (64-bit), Intel Core i5-6300U CPU @ 2.40 GHz, 8 GB RAM, Python 3.11.16, PyTorch 2.15.0+cpu
- **Previous Test Count (Phases 1–5B)**: 57
- **New Phase 6 Test Count**: 11 (9 unit + 2 integration)
- **Total**: **68 passed, 0 failed, 0 skipped** in **514.25s (0:08:34)**

## 3. Host Dependency Notes
- `mediapipe`, `dlib`, `cv2.face`, `ffmpeg`, `ffprobe`, and `matplotlib` are not installed on this host.
- Embedded audio extraction and mouth-landmark detection honestly report `unavailable` / `mouth_landmarks_unavailable` on real inputs unless `--audio` or an installed landmark backend is provided.
- Integration tests verified full pipeline execution using synthetic MP4+WAV fixtures and an explicit `DeterministicTestMouthBackend` test double.
