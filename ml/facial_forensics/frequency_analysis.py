"""
TRUTHNET Phase 3 — Frequency-Domain Artifact Analysis
Computes centered 2D Fast Fourier Transform (FFT) spectral energy distributions
and checks for periodic spectral peaks. Exploratory indicator only.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import cv2


class FrequencyAnalyzer:
    """Analyzes 2D spatial frequency distributions within facial crops."""

    def __init__(self, high_freq_radius_ratio: float = 0.50):
        self.high_freq_radius_ratio = high_freq_radius_ratio

    def analyze(self, aligned_rgb: np.ndarray) -> Dict[str, Any]:
        if aligned_rgb is None or aligned_rgb.ndim != 3 or aligned_rgb.shape[0] < 16 or aligned_rgb.shape[1] < 16:
            return {
                "status": "unavailable",
                "fft": {
                    "high_frequency_energy_ratio": None,
                    "low_frequency_energy": None,
                    "high_frequency_energy": None
                },
                "periodic_artifacts": {"detected": None, "peak_locations": []},
                "limitations": ["Input crop too small or invalid for 2D FFT analysis."]
            }

        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape

        # Hann window mitigates border discontinuity spectral leakage
        window = np.hanning(h)[:, None] * np.hanning(w)[None, :]
        windowed = gray * window

        fft_shift = np.fft.fftshift(np.fft.fft2(windowed))
        magnitude = np.abs(fft_shift)
        power = magnitude ** 2

        cy, cx = h // 2, w // 2
        y_idx, x_idx = np.ogrid[:h, :w]
        dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
        max_r = float(np.sqrt(cx ** 2 + cy ** 2)) + 1e-8

        high_mask = dist > (self.high_freq_radius_ratio * max_r)
        low_mask = ~high_mask

        low_energy = float(np.sum(power[low_mask]))
        high_energy = float(np.sum(power[high_mask]))
        total_energy = low_energy + high_energy + 1e-12
        hf_ratio = high_energy / total_energy

        # Periodic peak detection on log-magnitude spectrum outside DC center
        log_mag = np.log1p(magnitude)
        non_dc_mask = dist > (0.15 * max_r)
        peaks: List[Tuple[int, int]] = []
        if np.any(non_dc_mask):
            band_vals = log_mag[non_dc_mask]
            mean_val = float(np.mean(band_vals))
            std_val = float(np.std(band_vals))
            if std_val > 1e-6:
                thresh = mean_val + 4.5 * std_val
                peak_coords = np.argwhere((log_mag > thresh) & non_dc_mask)
                # Cap reported peaks to top 10 by magnitude
                if len(peak_coords) > 0:
                    sorted_coords = sorted(
                        peak_coords,
                        key=lambda rc: float(log_mag[rc[0], rc[1]]),
                        reverse=True
                    )[:10]
                    peaks = [(int(r), int(c)) for r, c in sorted_coords]

        return {
            "status": "success",
            "fft": {
                "high_frequency_energy_ratio": round(hf_ratio, 6),
                "low_frequency_energy": round(low_energy, 4),
                "high_frequency_energy": round(high_energy, 4),
                "high_freq_radius_cutoff": self.high_freq_radius_ratio
            },
            "periodic_artifacts": {
                "detected": len(peaks) > 0,
                "peak_count": len(peaks),
                "peak_locations": peaks
            },
            "limitations": [
                "Exploratory frequency indicator; no universal threshold separates GAN/diffusion from real imagery.",
                "JPEG compression, resizing interpolation, and sensor noise alter high-frequency spectral energy."
            ]
        }

    def compute_log_spectrum_image(self, aligned_rgb: np.ndarray) -> np.ndarray:
        """Returns an 8-bit normalized log-magnitude FFT visualization image."""
        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape
        window = np.hanning(h)[:, None] * np.hanning(w)[None, :]
        fft_shift = np.fft.fftshift(np.fft.fft2(gray * window))
        log_mag = np.log1p(np.abs(fft_shift))
        norm = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX)
        return np.uint8(norm)
