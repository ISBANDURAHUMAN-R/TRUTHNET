"""
TRUTHNET Phase 6 — Unit Tests for Audio-Video Temporal Alignment & Local Sync
Verifies exact offset sign convention: offset = visual_event_time - audio_event_time.
"""

import numpy as np
import pytest

from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.audio_video_alignment import AudioVideoAligner
from ml.av_forensics.synchronization_analyzer import SynchronizationAnalyzer


def test_alignment_offset_sign_convention():
    cfg = AVForensicsConfig(temporal_resolution_hz=25.0, max_offset_seconds=1.0, min_overlap_seconds=1.0)
    aligner = AudioVideoAligner(cfg)

    t = np.linspace(0.0, 4.0, 101)
    # Audio pulse at t = 1.5s
    a_sig = np.exp(-((t - 1.5) ** 2) / (2 * 0.12 ** 2))

    # 1. Near-zero offset
    r_zero = aligner.align(t.tolist(), a_sig.tolist(), t.tolist(), a_sig.tolist())
    assert r_zero["status"] == "success"
    assert r_zero["offset_seconds"] == pytest.approx(0.0, abs=0.05)
    assert r_zero["peak_correlation"] > 0.95

    # 2. Positive offset (+0.40s: visual event at 1.90s, audio at 1.50s -> 1.90 - 1.50 = +0.40s)
    v_late = np.exp(-((t - 1.90) ** 2) / (2 * 0.12 ** 2))
    r_pos = aligner.align(t.tolist(), a_sig.tolist(), t.tolist(), v_late.tolist())
    assert r_pos["status"] == "success"
    assert r_pos["offset_seconds"] == pytest.approx(0.40, abs=0.06)

    # 3. Negative offset (-0.36s: visual event at 1.14s, audio at 1.50s -> 1.14 - 1.50 = -0.36s)
    v_early = np.exp(-((t - 1.14) ** 2) / (2 * 0.12 ** 2))
    r_neg = aligner.align(t.tolist(), a_sig.tolist(), t.tolist(), v_early.tolist())
    assert r_neg["status"] == "success"
    assert r_neg["offset_seconds"] == pytest.approx(-0.36, abs=0.06)


def test_alignment_constant_and_no_overlap_guards():
    aligner = AudioVideoAligner()
    t = np.linspace(0.0, 3.0, 76)

    # Constant signal -> constant_signal
    r_const = aligner.align(t.tolist(), np.ones_like(t).tolist(), t.tolist(), np.sin(t).tolist())
    assert r_const["status"] == "constant_signal"
    assert r_const["offset_seconds"] is None

    # No overlap
    t2 = np.linspace(5.0, 8.0, 76)
    r_no_ov = aligner.align(t.tolist(), np.sin(t).tolist(), t2.tolist(), np.sin(t2).tolist())
    assert r_no_ov["status"] == "insufficient_overlap"


def test_local_synchronization_abrupt_offset_jump():
    cfg = AVForensicsConfig(
        temporal_resolution_hz=25.0,
        window_duration_seconds=2.0,
        window_step_seconds=2.0,
        max_offset_seconds=0.8,
        local_offset_jump_threshold_seconds=0.30
    )
    sync = SynchronizationAnalyzer(cfg)

    t = np.linspace(0.0, 4.0, 101)
    # Audio pulses at 1.0s and 3.0s
    a_sig = np.exp(-((t - 1.0) ** 2) / (2 * 0.10 ** 2)) + np.exp(-((t - 3.0) ** 2) / (2 * 0.10 ** 2))
    # Visual pulse 1 aligned (1.0s), visual pulse 2 delayed by +0.50s (3.5s)
    v_sig = np.exp(-((t - 1.0) ** 2) / (2 * 0.10 ** 2)) + np.exp(-((t - 3.5) ** 2) / (2 * 0.10 ** 2))

    res = sync.analyze_local_windows(t.tolist(), a_sig.tolist(), t.tolist(), v_sig.tolist(), track_id="track_0001")
    assert res["status"] == "success"
    assert len(res["offset_shift_events"]) >= 1
