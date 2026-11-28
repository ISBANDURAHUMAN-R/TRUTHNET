"""
TRUTHNET Phase 5 — Audio Segmentation Engine
Supports fixed, overlapping, energy-based VAD, and time-range segmentation.
Preserves exact sample indices and timestamps.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from ml.audio_forensics.config import AudioForensicsConfig


class AudioSegmenter:
    """Slices a 1D preprocessed audio signal into traceable segments."""

    def __init__(self, config: Optional[AudioForensicsConfig] = None):
        self.config = config or AudioForensicsConfig()

    def segment(self, signal_1d: np.ndarray, sample_rate: int) -> List[Dict[str, Any]]:
        n_samples = len(signal_1d)
        if n_samples == 0 or sample_rate <= 0:
            return []

        start_sample_bound = max(0, int(round(self.config.start_time_seconds * sample_rate)))
        end_sample_bound = (
            min(n_samples, int(round(self.config.end_time_seconds * sample_rate)))
            if self.config.end_time_seconds is not None
            else n_samples
        )
        if end_sample_bound <= start_sample_bound:
            return []

        seg_len = max(1, int(round(self.config.segment_duration_seconds * sample_rate)))
        min_len = max(1, int(round(self.config.min_segment_seconds * sample_rate)))

        mode = self.config.segmentation_mode
        if mode == "overlap":
            overlap_len = int(round(self.config.segment_overlap_seconds * sample_rate))
            step_len = max(1, seg_len - min(overlap_len, seg_len - 1))
        else:
            step_len = seg_len

        segments: List[Dict[str, Any]] = []
        cursor = start_sample_bound
        seg_idx = 1

        while cursor < end_sample_bound and len(segments) < self.config.max_segments:
            seg_end = min(end_sample_bound, cursor + seg_len)
            if (seg_end - cursor) < min_len:
                if len(segments) == 0:
                    # Preserve single short segment if entire recording is shorter than min_len
                    pass
                else:
                    break

            seg_audio = signal_1d[cursor:seg_end]
            rms = float(np.sqrt(np.mean(seg_audio ** 2))) if len(seg_audio) > 0 else 0.0

            if mode == "energy_vad" and rms < self.config.silence_threshold:
                status = "skipped_silence"
            else:
                status = "ready"

            segments.append({
                "segment_id": f"segment_{seg_idx:06d}",
                "start_seconds": round(cursor / float(sample_rate), 4),
                "end_seconds": round(seg_end / float(sample_rate), 4),
                "start_sample": int(cursor),
                "end_sample": int(seg_end),
                "sample_count": int(seg_end - cursor),
                "is_partial": (seg_end - cursor) < seg_len,
                "status": status,
                "audio": seg_audio
            })
            seg_idx += 1
            if seg_end >= end_sample_bound:
                break
            cursor += step_len

        return segments
