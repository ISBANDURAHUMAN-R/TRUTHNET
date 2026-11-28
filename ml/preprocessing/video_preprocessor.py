"""
TRUTHNET Video Preprocessing Pipeline
Provides container validation, video metadata extraction, SHA-256 integrity hashing,
configurable frame sampling (FPS-based / uniform), and scene transition detection.
"""

import os
import hashlib
from typing import Dict, Any, List, Tuple, Generator, Optional
import cv2
import numpy as np
import torch
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class VideoPreprocessingError(Exception):
    """Custom exception raised during video preprocessing failures."""
    pass


class VideoPreprocessor:
    """
    Forensic video preprocessor that extracts metadata, handles memory-efficient
    frame sampling, and detects temporal scene breaks for downstream forensic models.
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224), default_sample_fps: float = 2.0):
        self.target_size = target_size
        self.default_sample_fps = default_sample_fps
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize(target_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    @staticmethod
    def compute_sha256(file_path: str) -> str:
        """Computes the SHA-256 checksum of an input video file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def get_metadata(self, file_path: str) -> Dict[str, Any]:
        """Extracts container metadata, duration, frame rates, and integrity hashes."""
        if not os.path.exists(file_path):
            raise VideoPreprocessingError(f"Video file not found: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise VideoPreprocessingError(f"Target video file is empty: {file_path}")

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            raise VideoPreprocessingError(f"Could not open video stream or codec unsupported: {file_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = round(frame_count / max(1.0, fps), 2)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()

        cap.release()

        return {
            "file_size": file_size,
            "sha256": self.compute_sha256(file_path),
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": duration,
            "fourcc": fourcc
        }

    def sample_frames(
        self,
        file_path: str,
        sample_fps: Optional[float] = None,
        max_frames: int = 120
    ) -> List[Dict[str, Any]]:
        """
        Samples frames from video at a controlled rate (e.g., 2 FPS) to maintain
        strict memory efficiency and avoid GPU/CPU memory exhaustion.
        
        Returns a list of dicts with:
          - 'timestamp': float (seconds)
          - 'frame_idx': int
          - 'tensor': torch.Tensor of shape (3, H, W)
          - 'rgb_array': np.ndarray of shape (H, W, 3)
        """
        meta = self.get_metadata(file_path)
        fps = meta["fps"]
        target_fps = sample_fps or self.default_sample_fps
        frame_interval = max(1, int(round(fps / max(0.1, target_fps))))

        cap = cv2.VideoCapture(file_path)
        frames = []
        current_idx = 0

        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if current_idx % frame_interval == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor = self.transform(rgb_frame)
                timestamp = round(current_idx / max(1.0, fps), 3)

                frames.append({
                    "frame_idx": current_idx,
                    "timestamp": timestamp,
                    "tensor": tensor,
                    "rgb_array": rgb_frame
                })

            current_idx += 1

        cap.release()
        return frames

    def detect_scene_changes(self, frames: List[Dict[str, Any]], threshold: float = 0.5) -> List[float]:
        """
        Calculates correlation distance between consecutive frame HSV histograms.
        Identifies sharp scene cuts to avoid false positive temporal anomaly flags.
        """
        cuts = []
        prev_hist = None

        for item in frames:
            hsv = cv2.cvtColor(item["rgb_array"], cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

            if prev_hist is not None:
                # Correlation: 1.0 = identical, lower = different
                corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                if corr < threshold:
                    cuts.append(item["timestamp"])

            prev_hist = hist

        return cuts
