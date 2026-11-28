"""
TRUTHNET Phase 5 — Unit Tests for Audio & Acoustic Forensics
Covers validation, loading, metadata, mono/stereo preprocessing, resampling,
segmentation modes, quality assessment, feature extraction, spectral/temporal
analysis, honest untrained-checkpoint handling, and JSON/SHA-256 reporting.
"""

import os
import json
import wave
import tempfile
import numpy as np
import torch
import pytest

from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.audio_loader import AudioLoader, AudioLoadError
from ml.audio_forensics.audio_metadata import AudioMetadataExtractor
from ml.audio_forensics.audio_preprocessor import AudioForensicPreprocessor
from ml.audio_forensics.audio_segmenter import AudioSegmenter
from ml.audio_forensics.audio_quality import AudioQualityAssessor
from ml.audio_forensics.feature_extractor import AcousticFeatureExtractor
from ml.audio_forensics.spectral_analysis import SpectralAnalyzer
from ml.audio_forensics.audio_classifier import LogMelAudioCNN
from ml.audio_forensics.model_factory import AudioModelFactory
from ml.audio_forensics.inference_engine import AudioInferenceEngine
from ml.audio_forensics.report_generator import AudioReportGenerator


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def create_wav(path: str, duration_sec: float = 2.0, sr: int = 16000, channels: int = 1, freq: float = 440.0, amp: float = 0.5):
    n = int(duration_sec * sr)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    mono = amp * np.sin(2.0 * np.pi * freq * t)
    if channels == 2:
        stereo = np.stack([mono, mono * 0.5], axis=1)
        pcm = (np.clip(stereo, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    else:
        pcm = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return path


def test_audio_loader_errors_and_formats(temp_dir):
    with pytest.raises(AudioLoadError):
        AudioLoader.load(os.path.join(temp_dir, "missing.wav"))

    empty_wav = os.path.join(temp_dir, "empty.wav")
    open(empty_wav, "wb").close()
    with pytest.raises(AudioLoadError):
        AudioLoader.load(empty_wav)

    corrupt_wav = os.path.join(temp_dir, "corrupt.wav")
    with open(corrupt_wav, "wb") as f:
        f.write(b"NOT_A_RIFF_WAV_HEADER")
    with pytest.raises(AudioLoadError):
        AudioLoader.load(corrupt_wav)

    bad_ext = os.path.join(temp_dir, "audio.txt")
    with open(bad_ext, "w") as f:
        f.write("text")
    with pytest.raises(AudioLoadError):
        AudioLoader.load(bad_ext)


def test_metadata_stereo_and_resampling(temp_dir):
    wav_path = os.path.join(temp_dir, "stereo_44k.wav")
    create_wav(wav_path, duration_sec=1.0, sr=44100, channels=2)

    raw_2d, info = AudioLoader.load(wav_path)
    meta = AudioMetadataExtractor.extract(wav_path, info)
    assert meta["sample_rate"] == 44100
    assert meta["channels"] == 2
    assert meta["duration_seconds"] == pytest.approx(1.0, abs=0.01)
    assert len(meta["sha256"]) == 64

    prep = AudioForensicPreprocessor(AudioForensicsConfig(target_sample_rate=16000))
    sig_1d, prep_info = prep.process(raw_2d, meta["sample_rate"])
    assert sig_1d.ndim == 1
    assert len(sig_1d) == 16000
    assert prep_info["resampling_method"] == "scipy_signal_resample_fft"


def test_segmentation_modes_and_partial():
    sr = 16000
    sig = np.random.randn(int(4.5 * sr)).astype(np.float32) * 0.1

    # Fixed with partial final segment
    seg_fixed = AudioSegmenter(AudioForensicsConfig(segmentation_mode="fixed", segment_duration_seconds=2.0))
    res_f = seg_fixed.segment(sig, sr)
    assert len(res_f) == 3
    assert res_f[2]["is_partial"] is True
    assert res_f[2]["start_seconds"] == 4.0
    assert res_f[2]["end_seconds"] == 4.5

    # Overlapping
    seg_ov = AudioSegmenter(AudioForensicsConfig(segmentation_mode="overlap", segment_duration_seconds=2.0, segment_overlap_seconds=1.0))
    res_ov = seg_ov.segment(sig, sr)
    assert len(res_ov) == 4
    assert res_ov[1]["start_seconds"] == 1.0

    # Time range
    seg_tr = AudioSegmenter(AudioForensicsConfig(segmentation_mode="time_range", segment_duration_seconds=1.0, start_time_seconds=1.0, end_time_seconds=3.0))
    res_tr = seg_tr.segment(sig, sr)
    assert len(res_tr) == 2
    assert res_tr[0]["start_seconds"] == 1.0


def test_quality_silence_and_clipping():
    assessor = AudioQualityAssessor()

    silent = np.zeros(16000, dtype=np.float32)
    q_sil = assessor.assess(silent)
    assert q_sil["status"] == "unusable"

    clipped = np.ones(16000, dtype=np.float32)
    q_clip = assessor.assess(clipped)
    assert q_clip["clipping_ratio"] == 1.0
    assert q_clip["status"] == "low_quality"


def test_feature_extractor_short_and_standard():
    extractor = AcousticFeatureExtractor()

    # Very short signal (< n_fft=1024) must still succeed via safe padding
    short_sig = np.sin(np.linspace(0, 10, 200)).astype(np.float32) * 0.5
    f_short = extractor.extract(short_sig, 16000)
    assert f_short["status"] == "success"
    assert f_short["matrices"]["log_mel"].shape[0] == 80
    assert f_short["matrices"]["mfcc"].shape[0] == 13

    # Spectral analyzer on low-frequency sine (< 0.75 * Nyquist)
    spec = SpectralAnalyzer()
    obs = spec.analyze_segment("segment_000001", f_short)
    assert len(obs) >= 1
    assert obs[0]["threshold_type"] == "heuristic"


def test_model_and_honest_untrained_inference(temp_dir):
    model = AudioModelFactory.create("logmel_cnn")
    assert isinstance(model, LogMelAudioCNN)
    x = torch.randn(2, 1, 80, 100)
    logits = model(x)
    assert logits.shape == (2, 2)

    # 1. Missing checkpoint -> unavailable_untrained_model
    eng_none = AudioInferenceEngine(checkpoint_path=None)
    assert eng_none.model_available is False
    pred_none = eng_none.predict_segment(np.zeros((80, 50), dtype=np.float32))
    assert pred_none["inference_status"] == "unavailable_untrained_model"
    assert pred_none["probabilities"] is None

    # 2. Explicitly untrained checkpoint -> refused
    untrained_ckpt = os.path.join(temp_dir, "untrained.pt")
    torch.save({"trained": False, "model_state_dict": model.state_dict()}, untrained_ckpt)
    eng_untr = AudioInferenceEngine(checkpoint_path=untrained_ckpt)
    assert eng_untr.model_available is False

    # 3. Valid test-double trained checkpoint -> emits structured prediction
    trained_ckpt = os.path.join(temp_dir, "trained_double.pt")
    torch.save({
        "trained": True,
        "model_architecture": model.get_config(),
        "model_state_dict": model.state_dict()
    }, trained_ckpt)
    eng_ok = AudioInferenceEngine(checkpoint_path=trained_ckpt)
    assert eng_ok.model_available is True
    pred_ok = eng_ok.predict_segment(np.random.randn(80, 50).astype(np.float32))
    assert pred_ok["inference_status"] == "success"
    assert pred_ok["predicted_class"] in ("BONAFIDE", "SPOOF")


def test_audio_report_nan_and_hash():
    report = AudioReportGenerator.build_report(
        audio_metadata={"filename": "a.wav", "sha256": "deadbeef", "sample_rate": 16000, "channels": 1, "sample_count": 16000, "duration_seconds": 1.0},
        preprocessing_info={},
        quality_overall={"status": "usable"},
        models_info=[],
        segments=[],
        acoustic_features_overall={"nan_val": float("nan")},
        artifact_results={"spectral_observations": [], "temporal_analysis": {}, "artifacts": []},
        evidence_summary={"total_segments": 0, "analyzed_segments": 0, "skipped_segments": 0, "failed_segments": 0},
        visualizations=[],
        warnings=[],
        config_dict={}
    )
    assert report["acoustic_features"]["nan_val"] is None
    assert len(report["integrity"]["report_sha256"]) == 64
    json.dumps(report, allow_nan=False)
