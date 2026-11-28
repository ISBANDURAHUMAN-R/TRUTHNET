"""
TRUTHNET Exploratory Facial Artifact Analyzer
Computes physical and frequency-domain statistical cues on aligned facial imagery:
1. Boundary blending discontinuity (LAB color delta + Sobel seam gradient ratio)
2. 2D FFT high-frequency spectral energy ratio
3. Local texture sharpness disparity (Laplacian variance across anatomical zones)

SCIENTIFIC SAFEGUARD:
These metrics are exploratory forensic indicators, NOT independently validated
deepfake detectors. Natural lighting, makeup, JPEG compression, or shallow depth-of-field
can influence these signals.
"""

from typing import Dict, Any, Tuple
import numpy as np
import cv2


class FacialArtifactAnalyzer:
    """
    Computes interpretable, exploratory spatial and frequency-domain indicators
    for aligned 224x224 facial imagery.
    """

    def compute_boundary_blending_metrics(self, aligned_rgb: np.ndarray) -> Dict[str, float]:
        """
        Compares the inner face oval against the outer perimeter band to detect
        color/illumination mismatches and sharp blending seam gradients.
        """
        h, w, _ = aligned_rgb.shape
        center = (w // 2, h // 2)

        # Inner face mask (ellipse covering central 55% of crop)
        inner_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(inner_mask, center, (int(w * 0.28), int(h * 0.34)), 0, 0, 360, 255, -1)

        # Outer band mask (ring outside the inner face)
        outer_ring = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(outer_ring, center, (int(w * 0.44), int(h * 0.48)), 0, 0, 360, 255, -1)
        outer_mask = cv2.subtract(outer_ring, inner_mask)

        # Seam band (narrow ring right on the boundary)
        seam_outer = np.zeros((h, w), dtype=np.uint8)
        seam_inner = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(seam_outer, center, (int(w * 0.32), int(h * 0.38)), 0, 0, 360, 255, -1)
        cv2.ellipse(seam_inner, center, (int(w * 0.24), int(h * 0.30)), 0, 0, 360, 255, -1)
        seam_mask = cv2.subtract(seam_outer, seam_inner)

        # 1. Perceptual LAB color distance between inner face and outer perimeter
        lab = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        inner_pixels = lab[inner_mask > 0]
        outer_pixels = lab[outer_mask > 0]

        if len(inner_pixels) > 0 and len(outer_pixels) > 0:
            lab_dist = float(np.linalg.norm(inner_pixels.mean(axis=0) - outer_pixels.mean(axis=0)))
        else:
            lab_dist = 0.0

        # 2. Sobel gradient magnitude ratio along the boundary seam vs inner face
        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)

        seam_grad = float(grad_mag[seam_mask > 0].mean()) if np.any(seam_mask > 0) else 0.0
        inner_grad = float(grad_mag[inner_mask > 0].mean()) if np.any(inner_mask > 0) else 1.0
        seam_gradient_ratio = seam_grad / max(inner_grad, 1e-5)

        return {
            "boundary_lab_color_delta": round(lab_dist, 4),
            "boundary_seam_gradient_ratio": round(seam_gradient_ratio, 4)
        }

    def compute_frequency_metrics(self, aligned_rgb: np.ndarray) -> Dict[str, float]:
        """
        Computes 2D FFT centered power spectrum and measures the fraction of
        energy residing in high spatial frequencies (r > 0.5 * r_max).
        """
        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        h, w = gray.shape

        # Apply Hann window to reduce edge spectral leakage
        hann_y = np.hanning(h)[:, None]
        hann_x = np.hanning(w)[None, :]
        windowed = gray * (hann_y * hann_x)

        fft = np.fft.fft2(windowed)
        fft_shift = np.fft.fftshift(fft)
        power = np.abs(fft_shift) ** 2

        cy, cx = h // 2, w // 2
        y_idx, x_idx = np.ogrid[:h, :w]
        dist = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
        max_r = np.sqrt(cx ** 2 + cy ** 2)

        total_energy = float(np.sum(power)) + 1e-12
        high_freq_mask = dist > (0.5 * max_r)
        high_freq_energy = float(np.sum(power[high_freq_mask]))

        return {
            "high_frequency_energy_ratio": round(high_freq_energy / total_energy, 6),
            "log_spectral_mean": round(float(np.mean(np.log1p(power))), 4)
        }

    def compute_texture_disparity(
        self,
        aligned_rgb: np.ndarray,
        regions: Dict[str, Tuple[int, int, int, int]]
    ) -> Dict[str, Any]:
        """
        Computes Laplacian sharpness variance per anatomical region and measures
        relative variance disparity across the face.
        """
        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)

        region_vars: Dict[str, float] = {}
        for name, (x1, y1, x2, y2) in regions.items():
            patch = lap[y1:y2, x1:x2]
            if patch.size > 0:
                region_vars[name] = round(float(np.var(patch)), 4)

        if len(region_vars) >= 2:
            vals = list(region_vars.values())
            max_v = max(vals)
            min_v = min(vals)
            disparity = (max_v - min_v) / max(np.mean(vals), 1e-5)
        else:
            disparity = 0.0

        return {
            "region_laplacian_variance": region_vars,
            "texture_variance_disparity": round(float(disparity), 4)
        }

    def analyze(
        self,
        aligned_rgb: np.ndarray,
        regions: Dict[str, Tuple[int, int, int, int]]
    ) -> Dict[str, Any]:
        """Runs all exploratory spatial and frequency-domain analyses."""
        boundary = self.compute_boundary_blending_metrics(aligned_rgb)
        freq = self.compute_frequency_metrics(aligned_rgb)
        texture = self.compute_texture_disparity(aligned_rgb, regions)

        return {
            "status": "exploratory_indicator",
            "warning": (
                "Exploratory physical/frequency cues only; not independently validated "
                "as standalone deepfake proof."
            ),
            **boundary,
            **freq,
            **texture
        }
