"""
TRUTHNET Phase 6 — Audio-Video Temporal Alignment
Computes normalized cross-correlation between audio speech-activity and
visual mouth-motion signals on a common temporal grid.

OFFSET SIGN CONVENTION:
  offset_seconds = visual_event_time - audio_event_time
  Positive (+) offset: visual event occurs LATER than audio event.
  Negative (-) offset: visual event occurs EARLIER than audio event.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.timeline import MasterTimeline


class AudioVideoAligner:
    """Normalized cross-correlation aligner with explicit sign convention and zero-variance guards."""

    def __init__(self, config: Optional[AVForensicsConfig] = None):
        self.config = config or AVForensicsConfig()
        self.timeline = MasterTimeline(
            video_start_offset=self.config.video_start_offset_seconds,
            audio_start_offset=self.config.audio_start_offset_seconds,
            resolution_hz=self.config.temporal_resolution_hz
        )

    def align(
        self,
        audio_timestamps: List[float],
        audio_activity: List[float],
        visual_timestamps: List[float],
        visual_motion: List[float]
    ) -> Dict[str, Any]:
        t_a = np.asarray(audio_timestamps, dtype=float)
        v_a = np.asarray(audio_activity, dtype=float)
        t_v = np.asarray(visual_timestamps, dtype=float)
        v_v = np.asarray(visual_motion, dtype=float)

        t_grid, a_grid, v_grid = self.timeline.resample_to_common_grid(t_a, v_a, t_v, v_v)
        if len(t_grid) < 4:
            return {
                "status": "insufficient_overlap",
                "offset_seconds": None,
                "peak_correlation": None,
                "reliability": "unavailable",
                "valid_duration_seconds": 0.0,
                "usable_samples": len(t_grid),
                "algorithm": "normalized_cross_correlation",
                "reason": "Insufficient overlapping temporal coverage between audio and visual streams."
            }

        valid_duration = float(t_grid[-1] - t_grid[0])
        if valid_duration < self.config.min_overlap_seconds:
            return {
                "status": "insufficient_overlap",
                "offset_seconds": None,
                "peak_correlation": None,
                "reliability": "unavailable",
                "valid_duration_seconds": round(valid_duration, 4),
                "usable_samples": len(t_grid),
                "algorithm": "normalized_cross_correlation",
                "reason": f"Overlapping duration ({valid_duration:.2f}s) below min_overlap_seconds ({self.config.min_overlap_seconds}s)."
            }

        std_a = float(np.std(a_grid))
        std_v = float(np.std(v_grid))
        if std_a < self.config.min_signal_std or std_v < self.config.min_signal_std:
            return {
                "status": "constant_signal",
                "offset_seconds": None,
                "peak_correlation": None,
                "reliability": "unavailable",
                "valid_duration_seconds": round(valid_duration, 4),
                "usable_samples": len(t_grid),
                "algorithm": "normalized_cross_correlation",
                "reason": "Constant or near-zero-variance audio or visual signal; correlation undefined."
            }

        res_hz = self.config.temporal_resolution_hz
        max_lag_steps = int(round(self.config.max_offset_seconds * res_hz))
        max_lag_steps = min(max_lag_steps, len(t_grid) // 2)

        lags_sec: List[float] = []
        corrs: List[float] = []

        for k in range(-max_lag_steps, max_lag_steps + 1):
            if k >= 0:
                a_seg = a_grid[:len(a_grid) - k]
                v_seg = v_grid[k:]
            else:
                a_seg = a_grid[-k:]
                v_seg = v_grid[:len(v_grid) + k]

            if len(a_seg) < 4:
                continue

            sa = float(np.std(a_seg))
            sv = float(np.std(v_seg))
            if sa < 1e-9 or sv < 1e-9:
                corr = 0.0
            else:
                corr = float(np.mean(((a_seg - np.mean(a_seg)) / sa) * ((v_seg - np.mean(v_seg)) / sv)))

            lags_sec.append(round(k / res_hz, 4))
            corrs.append(round(corr, 6))

        if not corrs:
            return {
                "status": "insufficient_overlap",
                "offset_seconds": None,
                "peak_correlation": None,
                "reliability": "unavailable",
                "valid_duration_seconds": round(valid_duration, 4),
                "usable_samples": len(t_grid),
                "algorithm": "normalized_cross_correlation",
                "reason": "No valid lag windows available."
            }

        best_idx = int(np.argmax(corrs))
        best_offset = lags_sec[best_idx]
        best_corr = corrs[best_idx]
        reliability = "moderate_or_high" if best_corr >= self.config.min_reliable_correlation else "low_correlation"

        return {
            "status": "success",
            "offset_seconds": best_offset,
            "offset_sign_convention": "offset = visual_event_time - audio_event_time",
            "peak_correlation": round(best_corr, 4),
            "reliability": reliability,
            "search_range_seconds": [-self.config.max_offset_seconds, self.config.max_offset_seconds],
            "temporal_resolution_hz": res_hz,
            "valid_duration_seconds": round(valid_duration, 4),
            "usable_samples": len(t_grid),
            "algorithm": "normalized_cross_correlation",
            "lag_curve": {"offsets_seconds": lags_sec, "correlations": corrs}
        }
