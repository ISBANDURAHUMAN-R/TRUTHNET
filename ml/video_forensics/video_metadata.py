"""
TRUTHNET Phase 4 — Video Metadata Extractor
Extracts container metadata using OpenCV and optional FFprobe, preserves
discrepancies, reuses Phase 1 SHA-256 hashing, and marks unavailable fields explicitly.
"""

import os
import json
import shutil
import subprocess
from typing import Dict, Any, Optional, List
import cv2

from ml.preprocessing.video_preprocessor import VideoPreprocessor
from ml.video_forensics.video_loader import VideoLoader


class VideoMetadataExtractor:
    """Extracts traceable technical metadata from video containers."""

    @staticmethod
    def _probe_ffprobe(video_path: str) -> Optional[Dict[str, Any]]:
        ffprobe_bin = shutil.which("ffprobe")
        if not ffprobe_bin:
            return None
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin, "-v", "quiet", "-print_format", "json",
                    "-show_format", "-show_streams", video_path
                ],
                capture_output=True,
                text=True,
                timeout=10
            )
            if proc.returncode != 0:
                return None
            return json.loads(proc.stdout)
        except Exception:
            return None

    @classmethod
    def extract(cls, video_path: str) -> Dict[str, Any]:
        VideoLoader.validate_readable(video_path)

        file_size = os.path.getsize(video_path)
        sha256 = VideoPreprocessor.compute_sha256(video_path)

        with VideoLoader.open_stream(video_path) as cap:
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            codec = "".join([chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]).strip("\x00 ") or None

        fps: Optional[float] = round(raw_fps, 4) if raw_fps > 0 else None
        frame_count: Optional[int] = raw_count if raw_count > 0 else None
        duration_seconds: Optional[float] = (
            round(frame_count / fps, 3) if (fps and frame_count) else None
        )

        pixel_format: Optional[str] = None
        discrepancies: List[str] = []
        ffprobe_data = cls._probe_ffprobe(video_path)
        sources = ["opencv"]

        if ffprobe_data:
            sources.append("ffprobe")
            video_streams = [s for s in ffprobe_data.get("streams", []) if s.get("codec_type") == "video"]
            if video_streams:
                vs = video_streams[0]
                pixel_format = vs.get("pix_fmt")
                if not codec:
                    codec = vs.get("codec_name")
                ff_w = vs.get("width")
                ff_h = vs.get("height")
                if ff_w and ff_h and (ff_w != width or ff_h != height):
                    discrepancies.append(f"Resolution mismatch: OpenCV={width}x{height}, FFprobe={ff_w}x{ff_h}")

        return {
            "filename": os.path.basename(video_path),
            "sha256": sha256,
            "file_size_bytes": file_size,
            "width": width if width > 0 else None,
            "height": height if height > 0 else None,
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": duration_seconds,
            "codec": codec,
            "pixel_format": pixel_format,
            "metadata_sources": sources,
            "discrepancies": discrepancies
        }
