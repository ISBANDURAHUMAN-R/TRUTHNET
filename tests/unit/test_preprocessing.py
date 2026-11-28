"""
TRUTHNET Unit Test Suite — Preprocessing & Dataset Manifest
Tests image, video, audio preprocessing pipelines, SHA-256 integrity hashing,
and subject-disjoint partition logic.
"""

import os
import wave
import struct
import tempfile
import numpy as np
import cv2
from PIL import Image
import torch
import pytest

from ml.preprocessing.image_preprocessor import ImagePreprocessor, ImagePreprocessingError
from ml.preprocessing.video_preprocessor import VideoPreprocessor, VideoPreprocessingError
from ml.preprocessing.audio_preprocessor import AudioPreprocessor, AudioPreprocessingError
from ml.datasets.dataset_manifest import (
    DatasetManifest, ForensicSample, ModalityType, ForensicLabel
)

@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield td


def create_dummy_image(path: str, width: int = 128, height: int = 128, fmt: str = "JPEG"):
    """Helper creating a valid synthetic image file."""
    img_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    img.save(path, format=fmt)
    return path


def create_dummy_video(path: str, num_frames: int = 30, width: int = 160, height: int = 120, fps: int = 15):
    """Helper creating a valid synthetic video file using OpenCV VideoWriter."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(num_frames):
        # Create subtle color variation across frames
        frame = np.full((height, width, 3), (i * 8) % 255, dtype=np.uint8)
        out.write(frame)
    out.release()
    return path


def create_dummy_wav(path: str, duration_sec: float = 1.0, sample_rate: int = 16000, freq: float = 440.0):
    """Helper creating a valid synthetic 16-bit PCM WAV audio file."""
    n_samples = int(duration_sec * sample_rate)
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Generate sine wave
        t = np.linspace(0, duration_sec, n_samples, endpoint=False)
        waveform = 0.5 * np.sin(2 * np.pi * freq * t)
        raw_pcm = (waveform * 32767).astype(np.int16).tobytes()
        wf.writeframes(raw_pcm)
    return path


# ============================================================================
# IMAGE PREPROCESSING TESTS
# ============================================================================

def test_image_preprocessor_validation(temp_dir):
    preprocessor = ImagePreprocessor(target_size=(224, 224))

    # Test valid JPEG
    valid_jpg = os.path.join(temp_dir, "test.jpg")
    create_dummy_image(valid_jpg, fmt="JPEG")
    meta = preprocessor.extract_metadata(valid_jpg)

    assert meta["valid"] is True
    assert meta["width"] == 128
    assert meta["height"] == 128
    assert meta["mime_type"] == "image/jpeg"
    assert len(meta["sha256"]) == 64

    # Test tensor preprocessing
    tensor, proc_meta = preprocessor.preprocess_image(valid_jpg)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 3, 224, 224)
    assert proc_meta["sha256"] == meta["sha256"]


def test_image_preprocessor_corrupt_file(temp_dir):
    preprocessor = ImagePreprocessor()
    corrupt_file = os.path.join(temp_dir, "corrupt.jpg")
    with open(corrupt_file, "wb") as f:
        f.write(b"NOT_AN_IMAGE_FILE_DATA")

    with pytest.raises(ImagePreprocessingError):
        preprocessor.preprocess_image(corrupt_file)


# ============================================================================
# VIDEO PREPROCESSING TESTS
# ============================================================================

def test_video_preprocessor(temp_dir):
    preprocessor = VideoPreprocessor(target_size=(224, 224), default_sample_fps=5.0)
    video_path = os.path.join(temp_dir, "test.mp4")
    create_dummy_video(video_path, num_frames=30, fps=15)

    meta = preprocessor.get_metadata(video_path)
    assert meta["fps"] == 15.0
    assert meta["frame_count"] == 30
    assert meta["duration_seconds"] == 2.0
    assert len(meta["sha256"]) == 64

    # Sample frames (at 5 FPS from 15 FPS video -> ~10 frames)
    frames = preprocessor.sample_frames(video_path, sample_fps=5.0)
    assert len(frames) > 0
    assert frames[0]["tensor"].shape == (3, 224, 224)
    assert "timestamp" in frames[0]


# ============================================================================
# AUDIO PREPROCESSING TESTS
# ============================================================================

def test_audio_preprocessor(temp_dir):
    preprocessor = AudioPreprocessor(target_sample_rate=16000, n_mels=80)
    wav_path = os.path.join(temp_dir, "test.wav")
    create_dummy_wav(wav_path, duration_sec=1.5, sample_rate=16000)

    tensor, meta = preprocessor.preprocess_audio(wav_path)
    assert isinstance(tensor, torch.Tensor)
    # Shape should be (1, 1, n_mels, time_frames)
    assert tensor.dim() == 4
    assert tensor.shape[0] == 1
    assert tensor.shape[1] == 1
    assert tensor.shape[2] == 80  # n_mels
    assert meta["target_sample_rate"] == 16000
    assert len(meta["sha256"]) == 64


# ============================================================================
# DATASET MANIFEST & PARTITIONING TESTS
# ============================================================================

def test_dataset_manifest_deduplication_and_split(temp_dir):
    manifest = DatasetManifest(name="TestForensicManifest", description="Unit test catalog")

    # Add 10 samples across 4 subjects
    for i in range(10):
        subject = f"subject_{i % 4}"
        sample = ForensicSample(
            sample_id=f"sample_{i}",
            file_path=f"/dummy/path_{i}.mp4",
            sha256=f"hash_{i:064d}",
            modality=ModalityType.VIDEO,
            label=ForensicLabel.FAKE if i % 2 == 0 else ForensicLabel.REAL,
            manipulation_method="Deepfakes" if i % 2 == 0 else "Authentic",
            source_dataset="FaceForensics++",
            subject_id=subject
        )
        assert manifest.add_sample(sample) is True

    # Test duplicate rejection
    dup_sample = ForensicSample(
        sample_id="sample_duplicate",
        file_path="/dummy/path_dup.mp4",
        sha256=f"hash_{0:064d}",  # Same sha256 as sample_0
        modality=ModalityType.VIDEO,
        label=ForensicLabel.FAKE,
        manipulation_method="Deepfakes",
        source_dataset="FaceForensics++",
        subject_id="subject_0"
    )
    assert manifest.add_sample(dup_sample) is False  # Must reject duplicate

    # Test Subject-Disjoint Partitioning
    split_counts = manifest.create_subject_disjoint_split(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    assert sum(split_counts.values()) == 10

    # Verify zero identity leakage across splits
    train_subjects = {s.subject_id for s in manifest.samples.values() if s.split == "train"}
    val_subjects = {s.subject_id for s in manifest.samples.values() if s.split == "val"}
    test_subjects = {s.subject_id for s in manifest.samples.values() if s.split == "test"}

    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)

    # Test JSON export and load
    json_path = os.path.join(temp_dir, "manifest.json")
    manifest.export_json(json_path)
    loaded = DatasetManifest.load_json(json_path)
    assert len(loaded.samples) == 10
    assert loaded.get_summary_statistics()["total_samples"] == 10
