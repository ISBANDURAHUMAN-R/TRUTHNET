"""
TRUTHNET Phase 5 — Forensic Audio Dataset
Integrates with Phase 1 DatasetManifest for speaker-disjoint audio training/evaluation.
"""

import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from ml.datasets.dataset_manifest import DatasetManifest, ForensicSample, ForensicLabel, ModalityType
from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.audio_loader import AudioLoader
from ml.audio_forensics.audio_preprocessor import AudioForensicPreprocessor
from ml.audio_forensics.feature_extractor import AcousticFeatureExtractor


class ForensicAudioDataset(Dataset):
    """PyTorch Dataset mapping audio manifests to fixed-frame Log-Mel spectrogram tensors."""

    def __init__(
        self,
        samples: List[ForensicSample],
        split: Optional[str] = None,
        config: Optional[AudioForensicsConfig] = None,
        max_time_frames: int = 188  # ~3.0s at 16kHz / hop 256
    ):
        self.config = config or AudioForensicsConfig()
        self.max_time_frames = max_time_frames
        self.samples = [s for s in samples if split is None or s.split == split]
        self.preprocessor = AudioForensicPreprocessor(config=self.config)
        self.extractor = AcousticFeatureExtractor(config=self.config)

    @classmethod
    def from_manifest(
        cls,
        manifest: DatasetManifest,
        split: Optional[str] = None,
        config: Optional[AudioForensicsConfig] = None
    ) -> "ForensicAudioDataset":
        audio_samples = [
            s for s in manifest.samples.values()
            if s.modality in (ModalityType.AUDIO, ModalityType.MULTIMODAL)
        ]
        return cls(samples=audio_samples, split=split, config=config)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        sample = self.samples[idx]
        raw_2d, info = AudioLoader.load(sample.file_path)
        sig_1d, _ = self.preprocessor.process(raw_2d, info["sample_rate"])
        feats = self.extractor.extract(sig_1d, self.config.target_sample_rate)
        log_mel = feats["matrices"]["log_mel"]

        # Pad or crop time dimension to max_time_frames for batch collation
        t_frames = log_mel.shape[1]
        if t_frames < self.max_time_frames:
            log_mel = np.pad(log_mel, ((0, 0), (0, self.max_time_frames - t_frames)), mode="constant")
        else:
            log_mel = log_mel[:, :self.max_time_frames]

        mean = float(np.mean(log_mel))
        std = float(np.std(log_mel)) + 1e-6
        norm_mel = (log_mel - mean) / std

        tensor = torch.tensor(norm_mel, dtype=torch.float32).unsqueeze(0)  # (1, n_mels, T)
        label_int = int(sample.label.value)
        return tensor, label_int, {"sample_id": sample.sample_id, "subject_id": sample.subject_id}
