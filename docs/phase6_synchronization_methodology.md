# TRUTHNET Phase 6 — Synchronization Methodology & Scientific Limitations

## 1. Speech Activity & Mouth Motion
- **Speech Activity** (`speech_activity.py`): Short-time RMS energy estimation (`40 ms` window, `20 ms` hop) explicitly labeled `energy_based_speech_activity_estimation`. It does not distinguish speech from music or background noise and produces no transcripts.
- **Mouth Motion** (`mouth_motion.py`): Computes inner/outer lip distance, mouth width, normalized opening ratio (`inner_lip_distance / norm_scale_px`), velocity, and acceleration per face track independently.

## 2. Cross-Correlation & Offset Sign Convention (`audio_video_alignment.py`)
Signals are resampled onto a uniform grid (`25.0 Hz`) over their overlapping duration and standardized within each candidate lag window `[-max_offset, +max_offset]`:
$$\text{offset\_seconds} = t_{\text{visual\_event}} - t_{\text{audio\_event}}$$
- **Positive (`+`) offset**: Visual mouth event occurs *later* than the corresponding audio event.
- **Negative (`-`) offset**: Visual mouth event occurs *earlier* than the corresponding audio event.
- **Guards**: Constant/zero-variance signals (`std < 1e-4`) and short overlaps (`< min_overlap_seconds`) return `constant_signal` or `insufficient_overlap` rather than a spurious correlation.

## 3. Local Windowed Synchronization (`synchronization_analyzer.py`)
Evaluates sliding windows (`2.0s` duration, `1.0s` step) to surface local offset shifts (`abs_offset_jump_seconds >= 0.30s`) while distinguishing `measured_consistent`, `candidate_synchronization_anomaly`, `low_quality_measurement`, and `insufficient_evidence`.

## 4. Scientific Limitations
Legitimate videos can exhibit audio-video offsets or low correlation due to:
- **Music, singing, and non-speech audio**
- **Multiple visible faces, off-screen speech, dubbing, and voice-over**
- **Occlusion, profile views, low-resolution faces, and facial tracking errors**
- **Variable frame rate (VFR), video editing cuts, natural speech pauses, and capture/encoder latency**

An observed synchronization offset is **investigative evidence**, never proof of deepfake manipulation.
