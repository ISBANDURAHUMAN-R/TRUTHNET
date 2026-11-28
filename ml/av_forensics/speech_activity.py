"""
TRUTHNET Phase 6 — Speech Activity Analysis
Estimates speech-activity intervals using short-time RMS energy and spectral energy.
Explicitly labeled as energy-based speech-activity estimation, not ASR/transcripts.
"""

from typing import Dict, Any, List, Optional
import numpy as np

from ml.av_forensics.config import AVForensicsConfig


class SpeechActivityDetector:
    """Energy-based voice/speech activity estimator over preprocessed 1D audio."""

    def __init__(self, config: Optional[AVForensicsConfig] = None):
        self.config = config or AVForensicsConfig()

    def analyze(
        self,
        signal_1d: Optional[np.ndarray],
        sample_rate: Optional[int],
        audio_start_offset: float = 0.0
    ) -> Dict[str, Any]:
        if signal_1d is None or sample_rate is None or sample_rate <= 0 or len(signal_1d) == 0:
            return {
                "status": "unavailable",
                "method": "energy_based_speech_activity_estimation",
                "timestamps": [],
                "activity_values": [],
                "speech_intervals": [],
                "non_speech_intervals": [],
                "reason": "Invalid or unavailable audio signal."
            }

        win_len = max(1, int(round((self.config.speech_frame_ms / 1000.0) * sample_rate)))
        hop_len = max(1, int(round((self.config.speech_hop_ms / 1000.0) * sample_rate)))

        if len(signal_1d) < win_len:
            rms_val = float(np.sqrt(np.mean(signal_1d ** 2)))
            ts = [round(audio_start_offset + len(signal_1d) / (2.0 * sample_rate), 4)]
            active = rms_val >= self.config.speech_energy_threshold
            return {
                "status": "insufficient_data" if len(signal_1d) < 16 else "success",
                "method": "energy_based_speech_activity_estimation",
                "timestamps": ts,
                "activity_values": [round(rms_val, 6)],
                "speech_intervals": [{"start_seconds": audio_start_offset, "end_seconds": round(audio_start_offset + len(signal_1d) / float(sample_rate), 4)}] if active else [],
                "non_speech_intervals": [] if active else [{"start_seconds": audio_start_offset, "end_seconds": round(audio_start_offset + len(signal_1d) / float(sample_rate), 4)}],
                "note": "Energy-based estimation only; does not distinguish speech from music or noise."
            }

        timestamps: List[float] = []
        rms_series: List[float] = []
        active_flags: List[bool] = []

        for start in range(0, len(signal_1d) - win_len + 1, hop_len):
            chunk = signal_1d[start:start + win_len]
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            center_t = audio_start_offset + (start + win_len / 2.0) / float(sample_rate)
            timestamps.append(round(center_t, 4))
            rms_series.append(round(rms, 6))
            active_flags.append(rms >= self.config.speech_energy_threshold)

        # Group contiguous active/inactive intervals
        speech_intervals = []
        non_speech_intervals = []
        if timestamps:
            curr_state = active_flags[0]
            seg_start = timestamps[0]
            for i in range(1, len(timestamps)):
                if active_flags[i] != curr_state:
                    iv = {"start_seconds": seg_start, "end_seconds": timestamps[i]}
                    (speech_intervals if curr_state else non_speech_intervals).append(iv)
                    curr_state = active_flags[i]
                    seg_start = timestamps[i]
            iv = {"start_seconds": seg_start, "end_seconds": timestamps[-1]}
            (speech_intervals if curr_state else non_speech_intervals).append(iv)

        return {
            "status": "success",
            "method": "energy_based_speech_activity_estimation",
            "timestamps": timestamps,
            "activity_values": rms_series,
            "speech_intervals": speech_intervals,
            "non_speech_intervals": non_speech_intervals,
            "active_ratio": round(sum(active_flags) / max(1, len(active_flags)), 4),
            "note": "Energy-based speech-activity estimation only; not a validated ASR or phoneme recognizer."
        }
