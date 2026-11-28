"""
TRUTHNET Phase 6 — Unit Tests for MasterTimeline
"""

import numpy as np
import pytest

from ml.av_forensics.timeline import MasterTimeline


def test_timeline_offsets_discontinuities_and_grid():
    tl = MasterTimeline(video_start_offset=0.5, audio_start_offset=0.0, resolution_hz=25.0)
    assert tl.time_origin_seconds == 0.0

    # VFR frames with a 1.0s gap discontinuity
    frames = [
        {"pts_seconds": 0.0, "decode_ok": True},
        {"pts_seconds": 0.2, "decode_ok": True},
        {"pts_seconds": 0.4, "decode_ok": True},
        {"pts_seconds": 1.6, "decode_ok": True},  # discontinuity
        {"pts_seconds": 1.8, "decode_ok": False},  # dropped
    ]
    summary = tl.build_timeline_summary(frames, audio_sample_count=48000, audio_sample_rate=16000)
    assert summary["video_span_seconds"] == [0.5, 2.3]
    assert summary["audio_span_seconds"] == [0.0, 3.0]
    assert summary["overlapping_span_seconds"] == [0.5, 2.3]
    assert summary["overlapping_duration_seconds"] == pytest.approx(1.8, abs=1e-4)
    assert summary["dropped_or_failed_frames"] == 1
    assert len(summary["timestamp_discontinuities"]) == 1

    # Common grid resampling
    t_a = np.linspace(0.0, 3.0, 76)
    v_a = np.sin(t_a)
    t_v = np.linspace(0.5, 2.3, 19)
    v_v = np.cos(t_v)
    tg, ag, vg = tl.resample_to_common_grid(t_a, v_a, t_v, v_v)
    assert len(tg) == len(ag) == len(vg)
    assert tg[0] == pytest.approx(0.5, abs=1e-4)
    assert tg[-1] <= 2.3 + 1e-4
