# TRUTHNET Phase 4 — Face Tracking & Temporal Analysis

## 1. Face Tracking Methodology (`face_tracking.py`)
`FaceTracker` associates bounding boxes across consecutive sampled frames using:
- **Bounding-Box IoU** (`track_min_iou = 0.20`)
- **Normalized Center Distance** (`track_max_center_dist_norm = 0.25` relative to frame diagonal)
- **One-to-One Greedy Assignment**: Sorted by `iou - center_dist_norm`, supporting multiple faces, missed detections (`track_max_missed_frames = 3`), and track creation/termination.
- **Identity Safeguard**: Every track explicitly records `"identity_verified": false` and `"association_method": "iou_and_center_distance"`. Bounding-box proximity does not verify personal identity.

---

## 2. Temporal Consistency Measurements (`consistency_analyzer.py`, `temporal_analysis.py`)
- **Prediction Consistency**: Tracks `abs_fake_prob_delta` between consecutive usable frames, `transition_count` (class flips), and rolling median / MAD-based `robust_z_score` (`rolling_window_size = 5`).
- **Geometry Consistency**: Computes per-track normalized center displacement, scale standard deviation, and aspect-ratio standard deviation.
- **Detection Continuity**: Records `continuity_ratio` and `detection_gaps` (start/end timestamps and missed frame IDs).

---

## 3. Heuristic Anomaly Detection (`anomaly_detection.py`)
Flags traceable temporal events using **explicitly labeled heuristic thresholds** (`"threshold_type": "heuristic"`):
1. `abs_fake_prob_delta >= 0.35` (medium/high severity)
2. `|rolling_robust_z_score| >= 2.5` (medium severity)
3. `normalized_bbox_displacement >= 0.20` (low severity)

### False-Positive Sources & Limitations
- Natural head movement, camera pans, lighting changes, compression artifacts, and scene cuts can trigger prediction jumps or bounding-box displacements.
- Heuristic thresholds are not empirically validated deepfake detectors; no trained LSTM/Transformer temporal model is claimed in Phase 4.
