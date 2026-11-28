"""
TRUTHNET Phase 4 — Configurable Frame Sampling Engine
Supports uniform, fixed_count, and time_range sampling with max_frames protection,
traceable frame IDs, original frame indices, timestamps, and duplicate detection.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import cv2

from ml.video_forensics.config import VideoForensicsConfig
from ml.video_forensics.video_loader import VideoLoader


class FrameSampler:
    """
    Streams video frames and extracts samples according to the configured strategy
    without loading the entire video into memory.
    """

    def __init__(self, config: Optional[VideoForensicsConfig] = None):
        self.config = config or VideoForensicsConfig()

    @staticmethod
    def _compute_duplicate_mad(prev_rgb: Optional[np.ndarray], curr_rgb: np.ndarray) -> Optional[float]:
        if prev_rgb is None:
            return None
        g1 = cv2.resize(cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY), (64, 64))
        g2 = cv2.resize(cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY), (64, 64))
        return round(float(np.mean(np.abs(g1.astype(np.float32) - g2.astype(np.float32)))), 4)

    def _compute_target_indices(
        self,
        total_frames: int,
        fps: float,
        method: str,
        interval_sec: float,
        fixed_count: int,
        start_sec: float,
        end_sec: Optional[float],
        max_frames: int
    ) -> Tuple[List[int], Dict[str, Any]]:
        if total_frames <= 0 or fps <= 0:
            return [], {"requested_interval_seconds": interval_sec, "actual_interval_seconds": None}

        start_idx = max(0, int(round(start_sec * fps)))
        end_idx = (
            min(total_frames - 1, int(round(end_sec * fps)))
            if end_sec is not None
            else total_frames - 1
        )
        if end_idx < start_idx:
            return [], {"requested_interval_seconds": interval_sec, "actual_interval_seconds": None}

        span = end_idx - start_idx + 1

        if method == "fixed_count":
            n = max(1, min(fixed_count, max_frames, span))
            indices = np.linspace(start_idx, end_idx, num=n, dtype=int).tolist()
            # Deduplicate indices while preserving order
            seen = set()
            unique_indices = [i for i in indices if not (i in seen or seen.add(i))]
            actual_interval = round((span / fps) / max(1, len(unique_indices)), 4)
            return unique_indices, {
                "requested_count": fixed_count,
                "actual_interval_seconds": actual_interval
            }

        # uniform or time_range
        step = max(1, int(round(interval_sec * fps)))
        indices = list(range(start_idx, end_idx + 1, step))
        if len(indices) > max_frames:
            indices = indices[:max_frames]

        actual_interval = round(step / fps, 4)
        return indices, {
            "requested_interval_seconds": interval_sec,
            "actual_interval_seconds": actual_interval
        }

    def sample(self, video_path: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracts sampled frames with traceable identifiers and timestamps.
        Returns dict with 'sampling_info' and 'frames' (each containing 'rgb_array' for downstream steps).
        """
        fps = metadata.get("fps") or 25.0
        total_frames = metadata.get("frame_count") or 0
        method = self.config.sampling_method

        target_indices, interval_info = self._compute_target_indices(
            total_frames=total_frames,
            fps=fps,
            method=method,
            interval_sec=self.config.sampling_interval_seconds,
            fixed_count=self.config.fixed_frame_count,
            start_sec=self.config.start_time_seconds,
            end_sec=self.config.end_time_seconds,
            max_frames=self.config.max_frames
        )
        target_set = set(target_indices)

        sampled_frames: List[Dict[str, Any]] = []
        decode_failures = 0
        prev_rgb: Optional[np.ndarray] = None

        with VideoLoader.open_stream(video_path) as cap:
            curr_idx = 0
            max_target = max(target_indices) if target_indices else -1

            while cap.isOpened() and curr_idx <= max_target:
                ret, bgr = cap.read()
                if curr_idx in target_set:
                    frame_num = len(sampled_frames) + 1
                    frame_id = f"frame_{frame_num:06d}"
                    timestamp_sec = round(curr_idx / fps, 4)

                    if not ret or bgr is None or bgr.size == 0:
                        decode_failures += 1
                        sampled_frames.append({
                            "frame_id": frame_id,
                            "frame_index": curr_idx,
                            "timestamp_seconds": timestamp_sec,
                            "width": metadata.get("width"),
                            "height": metadata.get("height"),
                            "sampling_method": method,
                            "duplicate": False,
                            "duplicate_mad": None,
                            "decode_ok": False,
                            "rgb_array": None
                        })
                    else:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        mad = self._compute_duplicate_mad(prev_rgb, rgb)
                        is_dup = (mad is not None and mad < self.config.duplicate_mad_threshold)
                        prev_rgb = rgb

                        h, w = rgb.shape[:2]
                        sampled_frames.append({
                            "frame_id": frame_id,
                            "frame_index": curr_idx,
                            "timestamp_seconds": timestamp_sec,
                            "width": int(w),
                            "height": int(h),
                            "sampling_method": method,
                            "duplicate": bool(is_dup),
                            "duplicate_mad": mad,
                            "decode_ok": True,
                            "rgb_array": rgb
                        })

                if not ret:
                    break
                curr_idx += 1

        return {
            "sampling_info": {
                "sampling_method": method,
                "max_frames_limit": self.config.max_frames,
                "sampled_frame_count": len(sampled_frames),
                "decode_failure_count": decode_failures,
                **interval_info
            },
            "frames": sampled_frames
        }
