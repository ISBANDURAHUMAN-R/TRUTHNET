"""
TRUTHNET Phase 6 — Unit Tests for SpeechActivityDetector
"""

import numpy as np
from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.speech_activity import SpeechActivityDetector


def test_speech_activity_signal_silence_and_invalid():
    det = SpeechActivityDetector(AVForensicsConfig(speech_energy_threshold=0.05))

    # 1. Invalid / empty
    assert det.analyze(None, 16000)["status"] == "unavailable"
    assert det.analyze(np.zeros(100), 0)["status"] == "unavailable"
    assert det.analyze(np.array([]), 16000)["status"] == "unavailable"

    # 2. Pure silence -> 0 speech intervals
    sil = np.zeros(16000, dtype=np.float32)
    r_sil = det.analyze(sil, 16000)
    assert r_sil["status"] == "success"
    assert r_sil["speech_intervals"] == []
    assert r_sil["active_ratio"] == 0.0

    # 3. Synthetic burst -> speech interval detected
    sig = np.zeros(32000, dtype=np.float32)
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    sig[8000:24000] = 0.3 * np.sin(2.0 * np.pi * 300.0 * t)
    r_sp = det.analyze(sig, 16000)
    assert r_sp["status"] == "success"
    assert r_sp["method"] == "energy_based_speech_activity_estimation"
    assert len(r_sp["speech_intervals"]) >= 1
    assert 0.3 < r_sp["active_ratio"] < 0.8
