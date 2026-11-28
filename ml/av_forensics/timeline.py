"""
TRUTHNET Phase 6 — Master Audio-Video Timeline
Provides a unified timestamp representation across VFR video frames, audio samples,
stream start offsets, dropped frames, and common temporal grid resampling.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np


class MasterTimeline:
    """Aligns video and audio stream timestamps onto a common documented time origin."""

    def __init__(
        self,
        video_start_offset: float = 0.0,
        audio_start_offset: float = 0.0,
        resolution_hz: float = 25.0
    ):
        self.video_start_offset = float(video_start_offset)
        self.audio_start_offset = float(audio_start_offset)
        self.resolution_hz = float(resolution_hz)
        self.time_origin_seconds = min(self.video_start_offset, self.audio_start_offset)

    def build_timeline_summary(
        self,
        video_frames: List[Dict[str, Any]],
        audio_sample_count: Optional[int],
        audio_sample_rate: Optional[int]
    ) -> Dict[str, Any]:
        video_timestamps = [
            round(float(f["pts_seconds"]) + self.video_start_offset, 4)
            for f in video_frames if f.get("pts_seconds") is not None
        ]
        dropped_frames = sum(1 for f in video_frames if not f.get("decode_ok", True))

        v_start = min(video_timestamps) if video_timestamps else None
        v_end = max(video_timestamps) if video_timestamps else None

        # Detect variable frame rate or timestamp discontinuities
        discontinuities = []
        if len(video_timestamps) >= 3:
            dts = np.diff(video_timestamps)
            med_dt = float(np.median(dts))
            for i, dt in enumerate(dts):
                if med_dt > 0 and (dt > 2.0 * med_dt or dt <= 0):
                    discontinuities.append({
                        "from_timestamp": video_timestamps[i],
                        "to_timestamp": video_timestamps[i + 1],
                        "delta_seconds": round(float(dt), 4)
                    })

        a_start = self.audio_start_offset if (audio_sample_count and audio_sample_rate) else None
        a_end = (
            round(self.audio_start_offset + (audio_sample_count / float(audio_sample_rate)), 4)
            if (audio_sample_count and audio_sample_rate and audio_sample_rate > 0)
            else None
        )

        overlap_start = max(v_start, a_start) if (v_start is not None and a_start is not None) else None
        overlap_end = min(v_end, a_end) if (v_end is not None and a_end is not None) else None
        overlap_duration = (
            round(max(0.0, overlap_end - overlap_start), 4)
            if (overlap_start is not None and overlap_end is not None)
            else 0.0
        )

        return {
            "time_origin_seconds": self.time_origin_seconds,
            "temporal_resolution_hz": self.resolution_hz,
            "video_start_offset_seconds": self.video_start_offset,
            "audio_start_offset_seconds": self.audio_start_offset,
            "video_span_seconds": [v_start, v_end],
            "audio_span_seconds": [a_start, a_end],
            "overlapping_span_seconds": [overlap_start, overlap_end] if overlap_duration > 0 else None,
            "overlapping_duration_seconds": overlap_duration,
            "dropped_or_failed_frames": dropped_frames,
            "timestamp_discontinuities": discontinuities
        }

    def resample_to_common_grid(
        self,
        t_audio: np.ndarray,
        v_audio: np.ndarray,
        t_video: np.ndarray,
        v_video: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolates both audio speech-activity and visual mouth-motion signals
        onto a uniform common temporal grid over their overlapping span.
        Returns (t_grid, audio_grid, video_grid).
        """
        if len(t_audio) < 2 or len(t_video) < 2:
            return np.array([]), np.array([]), np.array([])

        t_start = max(float(np.min(t_audio)), float(np.min(t_video)))
        t_end = min(float(np.max(t_audio)), float(np.max(t_video)))
        if t_end <= t_start:
            return np.array([]), np.array([]), np.array([])

        dt = 1.0 / self.resolution_hz
        n_pts = int(np.floor((t_end - t_start) / dt)) + 1
        if n_pts < 2:
            return np.array([]), np.array([]), np.array([])

        t_grid = np.linspace(t_start, t_start + (n_pts - 1) * dt, n_pts)
        a_grid = np.interp(t_grid, t_audio, v_audio)
        v_grid = np.interp(t_grid, t_video, v_video)
        return t_grid, a_grid, v_grid
