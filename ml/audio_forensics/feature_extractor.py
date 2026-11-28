"""
TRUTHNET Phase 5 — Acoustic Feature Extractor
Extracts time-domain, frequency-domain, Log-Mel spectrogram, MFCC, delta,
and delta-delta features using NumPy/SciPy and Phase 1 Mel filterbanks.
"""

from typing import Dict, Any, Optional
import numpy as np
from scipy import signal
from scipy.fftpack import dct

from ml.preprocessing.audio_preprocessor import AudioPreprocessor as Phase1AudioPreprocessor
from ml.audio_forensics.config import AudioForensicsConfig


class AcousticFeatureExtractor:
    """Computes reproducible acoustic feature summaries and 2D Log-Mel/MFCC matrices."""

    def __init__(self, config: Optional[AudioForensicsConfig] = None):
        self.config = config or AudioForensicsConfig()
        self._p1 = Phase1AudioPreprocessor(
            target_sample_rate=self.config.target_sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            n_mels=self.config.n_mels
        )

    @staticmethod
    def _compute_deltas(feat: np.ndarray) -> np.ndarray:
        if feat.shape[1] < 2:
            return np.zeros_like(feat)
        return np.gradient(feat, axis=1)

    def extract(self, segment_audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        if segment_audio is None or len(segment_audio) == 0:
            return {"status": "unavailable", "reason": "Empty audio segment."}

        # Handle very short segments by zero-padding to n_fft
        sig = segment_audio.astype(np.float32)
        if len(sig) < self.config.n_fft:
            sig = np.pad(sig, (0, self.config.n_fft - len(sig)), mode="constant")

        # 1. Time-domain
        rms = float(np.sqrt(np.mean(segment_audio ** 2)))
        peak = float(np.max(np.abs(segment_audio)))
        crest_factor = peak / max(rms, 1e-12)
        signs = np.signbit(segment_audio)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if len(segment_audio) > 1 else 0.0

        # 2. STFT & Frequency-domain
        freqs, _, stft_mat = signal.stft(
            sig,
            fs=sample_rate,
            nperseg=self.config.n_fft,
            noverlap=self.config.n_fft - self.config.hop_length,
            window="hann",
            boundary=None,
            padded=False
        )
        mag = np.abs(stft_mat)
        power = mag ** 2

        mean_mag = np.mean(mag, axis=1) + 1e-12
        mag_sum = float(np.sum(mean_mag))
        centroid_hz = float(np.sum(freqs * mean_mag) / mag_sum)
        bandwidth_hz = float(np.sqrt(np.sum(((freqs - centroid_hz) ** 2) * mean_mag) / mag_sum))

        # Spectral rolloff (85%)
        cum_energy = np.cumsum(np.mean(power, axis=1))
        total_e = float(cum_energy[-1]) + 1e-12
        rolloff_idx = int(np.searchsorted(cum_energy, self.config.spectral_rolloff_percent * total_e))
        rolloff_idx = min(rolloff_idx, len(freqs) - 1)
        rolloff_hz = float(freqs[rolloff_idx])

        # Spectral flatness & flux
        mean_pow = np.mean(power, axis=1) + 1e-12
        flatness = float(np.exp(np.mean(np.log(mean_pow))) / np.mean(mean_pow))
        if mag.shape[1] >= 2:
            flux = float(np.mean(np.sqrt(np.sum(np.diff(mag, axis=1) ** 2, axis=0))))
        else:
            flux = 0.0

        nyquist = sample_rate / 2.0
        hf_mask = freqs >= (self.config.high_freq_cutoff_ratio * nyquist)
        hf_ratio = float(np.sum(mean_pow[hf_mask]) / np.sum(mean_pow))

        # 3. Log-Mel & MFCCs (reusing Phase 1 Mel filterbank)
        mel_fb = self._p1._build_mel_filterbank(self.config.n_mels, self.config.n_fft, sample_rate)
        mel_spec = np.dot(mel_fb, power)
        log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))

        mfcc_full = dct(log_mel, type=2, axis=0, norm="ortho")[:self.config.n_mfcc, :]
        delta_mfcc = self._compute_deltas(mfcc_full)
        delta2_mfcc = self._compute_deltas(delta_mfcc)

        return {
            "status": "success",
            "time_domain": {
                "rms": round(rms, 6),
                "peak": round(peak, 6),
                "crest_factor": round(crest_factor, 4),
                "zero_crossing_rate": round(zcr, 6)
            },
            "frequency_domain": {
                "spectral_centroid_hz": round(centroid_hz, 2),
                "spectral_bandwidth_hz": round(bandwidth_hz, 2),
                "spectral_rolloff_hz": round(rolloff_hz, 2),
                "spectral_flatness": round(flatness, 6),
                "spectral_flux": round(flux, 4),
                "high_freq_energy_ratio": round(hf_ratio, 6)
            },
            "speech_features": {
                "log_mel_shape": list(log_mel.shape),
                "log_mel_mean_db": round(float(np.mean(log_mel)), 4),
                "log_mel_std_db": round(float(np.std(log_mel)), 4),
                "mfcc_mean": [round(float(v), 4) for v in np.mean(mfcc_full, axis=1)],
                "delta_mfcc_std": [round(float(v), 4) for v in np.std(delta_mfcc, axis=1)],
                "delta2_mfcc_std": [round(float(v), 4) for v in np.std(delta2_mfcc, axis=1)]
            },
            "matrices": {
                "log_mel": log_mel.astype(np.float32),
                "mfcc": mfcc_full.astype(np.float32)
            }
        }
