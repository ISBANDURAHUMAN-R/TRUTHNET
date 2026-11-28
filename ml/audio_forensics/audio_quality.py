"""
TRUTHNET Phase 5 — Audio Quality Assessment
Computes measurable signal-quality metrics (RMS, peak, clipping, silence,
DC offset, dynamic range, ZCR, spectral flatness, channel imbalance).
"""

from typing import Dict, Any, List, Optional
import numpy as np

from ml.audio_forensics.config import AudioForensicsConfig


class AudioQualityAssessor:
    """Evaluates signal quality with explicit statuses and non-destructive warnings."""

    def __init__(self, config: Optional[AudioForensicsConfig] = None):
        self.config = config or AudioForensicsConfig()

    def assess(
        self,
        signal_1d: np.ndarray,
        raw_audio_2d: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        if signal_1d is None or len(signal_1d) == 0:
            return {"status": "decode_error", "reasons": ["Empty or undecodable audio signal."]}
        if not np.all(np.isfinite(signal_1d)):
            return {"status": "decode_error", "reasons": ["Signal contains NaN or Inf values."]}

        abs_sig = np.abs(signal_1d)
        rms = float(np.sqrt(np.mean(signal_1d ** 2)))
        peak = float(np.max(abs_sig))
        dc_offset = float(np.mean(signal_1d))
        clipping_ratio = float(np.mean(abs_sig >= self.config.clipping_threshold))
        silence_ratio = float(np.mean(abs_sig < self.config.silence_threshold))

        # Dynamic range (peak to RMS in dB)
        crest_db = float(20.0 * np.log10((peak + 1e-12) / (rms + 1e-12))) if rms > 1e-9 else 0.0

        # Zero-crossing rate
        signs = np.signbit(signal_1d)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if len(signal_1d) > 1 else 0.0

        # Spectral flatness (geometric mean / arithmetic mean of power spectrum)
        spec_power = np.abs(np.fft.rfft(signal_1d)) ** 2 + 1e-12
        geo_mean = float(np.exp(np.mean(np.log(spec_power))))
        arith_mean = float(np.mean(spec_power))
        spectral_flatness = geo_mean / max(arith_mean, 1e-12)

        channel_imbalance = None
        if raw_audio_2d is not None and raw_audio_2d.ndim == 2 and raw_audio_2d.shape[1] >= 2:
            ch_rms = [float(np.sqrt(np.mean(raw_audio_2d[:, c] ** 2))) for c in range(raw_audio_2d.shape[1])]
            if max(ch_rms) > 1e-9:
                channel_imbalance = round(abs(ch_rms[0] - ch_rms[1]) / max(ch_rms), 4)

        reasons: List[str] = []
        severe = False

        if rms < self.config.min_rms_amplitude:
            reasons.append(f"Near-silent signal (RMS={rms:.6f} < {self.config.min_rms_amplitude}).")
            severe = True
        elif silence_ratio > self.config.max_silence_ratio:
            reasons.append(f"High silence ratio ({silence_ratio:.2f} > {self.config.max_silence_ratio}).")

        if clipping_ratio > self.config.max_clipping_ratio:
            reasons.append(f"Amplitude clipping detected ({clipping_ratio:.4f} > {self.config.max_clipping_ratio}).")

        if abs(dc_offset) > self.config.dc_offset_warning_threshold:
            reasons.append(f"Elevated DC offset ({dc_offset:.4f}).")

        status = "unusable" if severe else ("low_quality" if reasons else "usable")

        return {
            "status": status,
            "rms_amplitude": round(rms, 6),
            "peak_amplitude": round(peak, 6),
            "dc_offset": round(dc_offset, 6),
            "clipping_ratio": round(clipping_ratio, 6),
            "silence_ratio": round(silence_ratio, 4),
            "crest_factor_db": round(crest_db, 4),
            "zero_crossing_rate": round(zcr, 6),
            "spectral_flatness": round(spectral_flatness, 6),
            "channel_imbalance": channel_imbalance,
            "reasons": reasons
        }
