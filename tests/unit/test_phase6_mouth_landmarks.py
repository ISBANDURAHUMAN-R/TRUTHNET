"""
TRUTHNET Phase 6 — Unit Tests for Mouth Landmarks & Mouth Motion
"""

import numpy as np
import pytest

from ml.av_forensics.mouth_landmarks import create_mouth_landmark_backend, UnavailableMouthLandmarkBackend
from ml.av_forensics.mouth_motion import MouthMotionAnalyzer


def test_unavailable_mouth_landmark_backend_honesty():
    backend = create_mouth_landmark_backend("none")
    assert isinstance(backend, UnavailableMouthLandmarkBackend)
    assert backend.is_available is False

    res = backend.detect_mouth_landmarks(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=0, timestamp_seconds=0.0)
    assert res["status"] == "mouth_landmarks_unavailable"
    assert res["landmarks"] is None


def test_mouth_motion_with_synthetic_landmark_fixtures():
    analyzer = MouthMotionAnalyzer()

    # Empty / unavailable landmarks -> unavailable
    u_res = analyzer.analyze_track("track_0001", [{"status": "mouth_landmarks_unavailable", "landmarks": None}])
    assert u_res["status"] == "unavailable"

    # Synthetic deterministic landmark fixtures (software test only)
    records = []
    for i, ts in enumerate([0.0, 0.2, 0.4, 0.6]):
        aperture = 2.0 if i % 2 == 0 else 10.0
        records.append({
            "status": "success",
            "timestamp_seconds": ts,
            "landmarks": {
                "upper_inner_lip": {"x": 50.0, "y": 70.0},
                "lower_inner_lip": {"x": 50.0, "y": 70.0 + aperture},
                "left_mouth_corner": {"x": 30.0, "y": 72.0},
                "right_mouth_corner": {"x": 70.0, "y": 72.0},
                "norm_scale_px": 40.0
            }
        })

    res = analyzer.analyze_track("track_0001", records)
    assert res["status"] == "success"
    assert res["normalized_opening_ratio"] == [0.05, 0.25, 0.05, 0.25]
    assert len(res["velocity"]) == 3
    assert len(res["acceleration"]) == 2
