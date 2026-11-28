"""
TRUTHNET Phase 6 — Local Windowed Synchronization Analyzer
Detects local offset shifts across sliding time windows and distinguishes
measured temporal mismatch from low-quality or insufficient evidence.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.audio_video_alignment import AudioVideoAligner


class SynchronizationAnalyzer:
    """Performs windowed local audio-video synchronization analysis per face track."""

    def __init__(self, config: Optional[AVForensicsConfig] = None):
        self.config = config or AVForensicsConfig()
        self.aligner = AudioVideoAligner(config=self.config)

    def analyze_local_windows(
        self,
        audio_timestamps: List[float],
        audio_activity: List[float],
        visual_timestamps: List[float],
        visual_motion: List[float],
        track_id: str
    ) -> Dict[str, Any]:
        if not audio_timestamps or not visual_timestamps:
            return {
                "track_id": track_id,
                "status": "insufficient_evidence",
                "windows": [],
                "offset_shift_events": []
            }

        t_start = max(min(audio_timestamps), min(visual_timestamps))
        t_end = min(max(audio_timestamps), max(visual_timestamps))
        if t_end <= t_start:
            return {
                "track_id": track_id,
                "status": "insufficient_evidence",
                "windows": [],
                "offset_shift_events": []
            }

        win_dur = self.config.window_duration_seconds
        step = self.config.window_step_seconds

        a_ts = np.asarray(audio_timestamps, dtype=float)
        a_val = np.asarray(audio_activity, dtype=float)
        v_ts = np.asarray(visual_timestamps, dtype=float)
        v_val = np.asarray(visual_motion, dtype=float)

        windows: List[Dict[str, Any]] = []
        cursor = t_start
        win_idx = 1

        while cursor < t_end:
            w_end = min(t_end, cursor + win_dur)
            a_mask = (a_ts >= cursor) & (a_ts <= w_end)
            v_mask = (v_ts >= cursor) & (v_ts <= w_end)

            res = self.aligner.align(
                a_ts[a_mask].tolist(), a_val[a_mask].tolist(),
                v_ts[v_mask].tolist(), v_val[v_mask].tolist()
            )

            if res["status"] != "success":
                cat = "insufficient_evidence"
            elif res["reliability"] == "low_correlation":
                cat = "low_quality_measurement"
            elif abs(res["offset_seconds"]) >= self.config.significant_offset_threshold_seconds:
                cat = "candidate_synchronization_anomaly"
            else:
                cat = "measured_consistent"

            windows.append({
                "window_id": f"win_{win_idx:04d}",
                "start_seconds": round(cursor, 4),
                "end_seconds": round(w_end, 4),
                "status": res["status"],
                "category": cat,
                "local_offset_seconds": res["offset_seconds"],
                "local_correlation": res["peak_correlation"],
                "reliability": res["reliability"],
                "usable_samples": res["usable_samples"]
            })
            win_idx += 1
            if w_end >= t_end:
                break
            cursor += step

        # Detect abrupt offset shifts between reliable adjacent windows
        offset_shifts: List[Dict[str, Any]] = []
        reliable_wins = [w for w in windows if w["local_offset_seconds"] is not None and w["reliability"] == "moderate_or_high"]
        for i in range(1, len(reliable_wins)):
            prev_w = reliable_wins[i - 1]
            curr_w = reliable_wins[i]
            jump = abs(curr_w["local_offset_seconds"] - prev_w["local_offset_seconds"])
            if jump >= self.config.local_offset_jump_threshold_seconds:
                offset_shifts.append({
                    "from_window": prev_w["window_id"],
                    "to_window": curr_w["window_id"],
                    "timestamp_seconds": curr_w["start_seconds"],
                    "abs_offset_jump_seconds": round(jump, 4),
                    "threshold": self.config.local_offset_jump_threshold_seconds,
                    "threshold_type": "heuristic",
                    "limitations": "Natural pauses, head turns, or tracking gaps can shift local correlation peaks."
                })

        return {
            "track_id": track_id,
            "status": "success" if windows else "insufficient_evidence",
            "window_count": len(windows),
            "windows": windows,
            "offset_shift_events": offset_shifts
        }
