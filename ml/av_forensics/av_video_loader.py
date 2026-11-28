"""
TRUTHNET Phase 6 — Synchronized Video Stream Ingestion
Reuses Phase 4 VideoLoader and VideoMetadataExtractor while capturing
per-frame presentation timestamps (CAP_PROP_POS_MSEC) for VFR awareness.
"""

from typing import Dict, Any, List, Optional
import cv2

from ml.video_forensics.video_loader import VideoLoader
from ml.video_forensics.video_metadata import VideoMetadataExtractor


class AVVideoLoader:
    """Ingests video metadata and extracts presentation-timestamped frames."""

    @staticmethod
    def inspect_and_sample(
        video_path: str,
        sampling_interval_seconds: float = 0.2,
        max_frames: int = 120
    ) -> Dict[str, Any]:
        meta = VideoMetadataExtractor.extract(video_path)
        fps = meta.get("fps") or 25.0
        total_frames = meta.get("frame_count") or 0
        step = max(1, int(round(sampling_interval_seconds * fps)))

        frames: List[Dict[str, Any]] = []
        decode_failures = 0

        with VideoLoader.open_stream(video_path) as cap:
            curr_idx = 0
            while cap.isOpened() and len(frames) < max_frames:
                ret, bgr = cap.read()
                if not ret:
                    break

                if curr_idx % step == 0:
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    pts_sec = round(pos_msec / 1000.0, 4) if pos_msec > 0 else round(curr_idx / fps, 4)
                    if bgr is None or bgr.size == 0:
                        decode_failures += 1
                        frames.append({
                            "frame_index": curr_idx,
                            "pts_seconds": pts_sec,
                            "decode_ok": False,
                            "rgb_array": None
                        })
                    else:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        frames.append({
                            "frame_index": curr_idx,
                            "pts_seconds": pts_sec,
                            "decode_ok": True,
                            "rgb_array": rgb
                        })

                curr_idx += 1
                if total_frames > 0 and curr_idx >= total_frames:
                    break

        return {
            "metadata": meta,
            "frames": frames,
            "decode_failures": decode_failures
        }
