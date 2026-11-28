"""
TRUTHNET Phase 4 — Unit Tests for Video Forensics & Temporal Analysis
Tests video loading, metadata extraction, frame sampling, duplicate detection,
frame quality, face tracking, temporal consistency, anomaly detection,
video aggregation, and deterministic JSON/SHA-256 reporting.
"""

import os
import json
import tempfile
import numpy as np
import cv2
import pytest

from ml.video_forensics.config import VideoForensicsConfig
from ml.video_forensics.video_loader import VideoLoader, VideoLoadError
from ml.video_forensics.video_metadata import VideoMetadataExtractor
from ml.video_forensics.frame_sampler import FrameSampler
from ml.video_forensics.frame_quality import FrameQualityAssessor
from ml.video_forensics.face_tracking import FaceTracker
from ml.video_forensics.consistency_analyzer import ConsistencyAnalyzer
from ml.video_forensics.temporal_analysis import TemporalAnalyzer
from ml.video_forensics.anomaly_detection import TemporalAnomalyDetector
from ml.video_forensics.video_aggregator import VideoEvidenceAggregator
from ml.video_forensics.report_generator import VideoReportGenerator


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def create_synthetic_video(path: str, num_frames: int = 30, fps: float = 10.0, width: int = 160, height: int = 120, static_first_two: bool = False):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(num_frames):
        val = 50 if (static_first_two and i < 2) else (i * 12) % 255
        frame = np.full((height, width, 3), val, dtype=np.uint8)
        cv2.circle(frame, (40 + (i * 2) % 80, 60), 15, (200, 120, 80), -1)
        out.write(frame)
    out.release()
    return path


def test_video_loader_invalid_and_corrupt(temp_dir):
    with pytest.raises(VideoLoadError):
        VideoLoader.validate_readable(os.path.join(temp_dir, "missing.mp4"))

    bad_ext = os.path.join(temp_dir, "file.txt")
    with open(bad_ext, "w") as f:
        f.write("not a video")
    with pytest.raises(VideoLoadError):
        VideoLoader.validate_readable(bad_ext)

    corrupt_mp4 = os.path.join(temp_dir, "corrupt.mp4")
    with open(corrupt_mp4, "wb") as f:
        f.write(b"INVALID_MP4_BYTES_0000")
    with pytest.raises(VideoLoadError):
        VideoLoader.validate_readable(corrupt_mp4)


def test_video_metadata_and_sampling_modes(temp_dir):
    vid = os.path.join(temp_dir, "sample.mp4")
    create_synthetic_video(vid, num_frames=30, fps=10.0, width=160, height=120)

    meta = VideoMetadataExtractor.extract(vid)
    assert meta["width"] == 160
    assert meta["height"] == 120
    assert meta["fps"] == pytest.approx(10.0, abs=0.1)
    assert meta["frame_count"] == 30
    assert len(meta["sha256"]) == 64

    # Uniform sampling (every 1.0s -> 0, 10, 20)
    sampler_u = FrameSampler(VideoForensicsConfig(sampling_method="uniform", sampling_interval_seconds=1.0))
    res_u = sampler_u.sample(vid, meta)
    assert len(res_u["frames"]) == 3
    assert [f["frame_index"] for f in res_u["frames"]] == [0, 10, 20]
    assert [f["timestamp_seconds"] for f in res_u["frames"]] == [0.0, 1.0, 2.0]

    # Fixed-count sampling (5 frames)
    sampler_f = FrameSampler(VideoForensicsConfig(sampling_method="fixed_count", fixed_frame_count=5))
    res_f = sampler_f.sample(vid, meta)
    assert len(res_f["frames"]) == 5

    # Time-range sampling (1.0s to 2.0s at 0.5s interval -> indices 10, 15, 20)
    sampler_t = FrameSampler(VideoForensicsConfig(
        sampling_method="time_range", start_time_seconds=1.0, end_time_seconds=2.0, sampling_interval_seconds=0.5
    ))
    res_t = sampler_t.sample(vid, meta)
    assert [f["frame_index"] for f in res_t["frames"]] == [10, 15, 20]


def test_duplicate_frame_detection(temp_dir):
    vid = os.path.join(temp_dir, "dup.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(vid, fourcc, 10.0, (128, 128))
    identical = np.full((128, 128, 3), 100, dtype=np.uint8)
    for _ in range(5):
        out.write(identical)
    out.release()

    meta = VideoMetadataExtractor.extract(vid)
    sampler = FrameSampler(VideoForensicsConfig(sampling_method="uniform", sampling_interval_seconds=0.1))
    res = sampler.sample(vid, meta)
    assert res["frames"][0]["duplicate"] is False
    assert any(f["duplicate"] is True for f in res["frames"][1:])


def test_frame_quality_assessor():
    assessor = FrameQualityAssessor()

    err_q = assessor.assess({"decode_ok": False, "rgb_array": None, "width": 100, "height": 100})
    assert err_q["status"] == "decode_error"

    tiny_q = assessor.assess({"decode_ok": True, "rgb_array": np.zeros((32, 32, 3), dtype=np.uint8)})
    assert tiny_q["status"] == "unusable"

    flat_q = assessor.assess({"decode_ok": True, "rgb_array": np.full((128, 128, 3), 120, dtype=np.uint8)})
    assert flat_q["status"] == "low_quality"


def test_face_tracker_multiple_tracks_and_missed_detections():
    tracker = FaceTracker(VideoForensicsConfig(track_min_iou=0.2, track_max_missed_frames=2))
    frames = [
        {"frame_id": "f1", "timestamp_seconds": 0.0, "width": 200, "height": 200,
         "faces": [{"bbox": {"x": 20, "y": 20, "width": 40, "height": 40}},
                   {"bbox": {"x": 120, "y": 120, "width": 40, "height": 40}}]},
        {"frame_id": "f2", "timestamp_seconds": 1.0, "width": 200, "height": 200,
         "faces": [{"bbox": {"x": 22, "y": 22, "width": 40, "height": 40}}]},  # 2nd face missed
        {"frame_id": "f3", "timestamp_seconds": 2.0, "width": 200, "height": 200,
         "faces": [{"bbox": {"x": 24, "y": 24, "width": 40, "height": 40}},
                   {"bbox": {"x": 122, "y": 122, "width": 40, "height": 40}}]}
    ]
    tracks = tracker.track(frames)
    assert len(tracks) == 2
    assert all(t["identity_verified"] is False for t in tracks)
    assert tracks[0]["observation_count"] == 3
    assert tracks[1]["observation_count"] == 2


def test_temporal_consistency_anomalies_and_aggregator():
    frame_records = [
        {"frame_id": "f1", "timestamp_seconds": 0.0, "decode_ok": True, "inference_status": "success",
         "predicted_class_id": 0, "probabilities": {"real": 0.9, "fake": 0.1}, "faces": [{"bbox": {"x": 20, "y": 20, "width": 40, "height": 40}}]},
        {"frame_id": "f2", "timestamp_seconds": 1.0, "decode_ok": True, "inference_status": "success",
         "predicted_class_id": 1, "probabilities": {"real": 0.2, "fake": 0.8}, "faces": [{"bbox": {"x": 22, "y": 22, "width": 40, "height": 40}}]},
        {"frame_id": "f3", "timestamp_seconds": 2.0, "decode_ok": True, "inference_status": "skipped_duplicate",
         "predicted_class_id": None, "probabilities": {"real": None, "fake": None}, "faces": []}
    ]
    tracks = [{"track_id": "track_0001", "observations": [
        {"frame_id": "f1", "timestamp_seconds": 0.0, "bbox": {"x": 20, "y": 20, "width": 40, "height": 40}, "center_dist_norm": None},
        {"frame_id": "f2", "timestamp_seconds": 1.0, "bbox": {"x": 22, "y": 22, "width": 40, "height": 40}, "center_dist_norm": 0.01}
    ]}]
    meta = {"duration_seconds": 3.0, "frame_count": 30, "width": 200, "height": 200}

    t_analyzer = TemporalAnalyzer()
    t_res = t_analyzer.analyze(frame_records, tracks, meta)
    assert t_res["prediction_consistency"]["transition_count"] == 1
    assert t_res["prediction_consistency"]["max_abs_fake_prob_delta"] == pytest.approx(0.7, abs=1e-4)

    detector = TemporalAnomalyDetector()
    anomalies = detector.detect(t_res, tracks)
    assert len(anomalies) >= 1
    assert anomalies[0]["threshold_type"] == "heuristic"

    agg = VideoEvidenceAggregator()
    summary = agg.aggregate(meta, frame_records, tracks, t_res, anomalies)
    assert summary["analyzed_frames_count"] == 2
    assert summary["skipped_frames_count"] == 1
    assert summary["descriptive_statistics"]["mean_fake_probability"] == pytest.approx(0.45, abs=1e-4)


def test_report_generator_non_circular_hash_and_nan():
    report = VideoReportGenerator.build_report(
        video_metadata={"filename": "v.mp4", "sha256": "abc", "width": 100, "height": 100, "fps": 10.0, "frame_count": 10, "duration_seconds": 1.0},
        sampling_info={"sampling_method": "uniform"},
        models_info=[],
        frames=[],
        face_tracks=[],
        temporal_analysis={},
        anomalies=[],
        evidence_summary={"nan_test": float("nan")},
        visualizations=[],
        warnings=[],
        config_dict={}
    )
    assert report["evidence_summary"]["nan_test"] is None
    assert len(report["integrity"]["report_sha256"]) == 64
    json.dumps(report, allow_nan=False)
