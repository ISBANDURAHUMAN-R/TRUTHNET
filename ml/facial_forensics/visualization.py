"""
TRUTHNET Phase 3 — Forensic Visualization Engine
Generates deterministic PNG evidence visualizations without modifying source images.
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np
import cv2

from ml.facial_forensics.frequency_analysis import FrequencyAnalyzer


class ForensicVisualizer:
    """Renders and saves forensic inspection artifacts to a target directory."""

    def __init__(self, overlay_alpha: float = 0.45):
        self.overlay_alpha = overlay_alpha
        self.freq_analyzer = FrequencyAnalyzer()

    def generate_all(
        self,
        output_dir: str,
        prefix: str,
        rgb_image: np.ndarray,
        detection_result: Dict[str, Any],
        landmark_result: Optional[Dict[str, Any]],
        aligned_rgb: np.ndarray,
        region_result: Dict[str, Any],
        heatmap: Optional[np.ndarray] = None
    ) -> List[Dict[str, str]]:
        """Saves available visualization PNGs and returns a manifest of generated artifact paths."""
        os.makedirs(output_dir, exist_ok=True)
        artifacts: List[Dict[str, str]] = []

        # 1. Original with face bounding boxes
        bbox_canvas = rgb_image.copy()
        for face in detection_result.get("faces", []):
            b = face["bbox"]
            x, y, w, h = b["x"], b["y"], b["width"], b["height"]
            cv2.rectangle(bbox_canvas, (x, y), (x + w, y + h), (255, 40, 60), 2)
            cv2.putText(
                bbox_canvas, f"face_{face['face_id']}", (x, max(14, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 40, 60), 1, cv2.LINE_AA
            )
        p_bbox = os.path.join(output_dir, f"{prefix}_01_face_detection.png")
        cv2.imwrite(p_bbox, cv2.cvtColor(bbox_canvas, cv2.COLOR_RGB2BGR))
        artifacts.append({"type": "face_detection", "path": p_bbox})

        # 2. Landmarks visualization on original image
        if landmark_result and landmark_result.get("landmarks"):
            lm_canvas = rgb_image.copy()
            for lm_name, pt in landmark_result["landmarks"].items():
                cv2.circle(lm_canvas, (pt["x"], pt["y"]), 4, (0, 212, 255), -1)
                cv2.putText(
                    lm_canvas, lm_name, (pt["x"] + 5, pt["y"] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 212, 255), 1, cv2.LINE_AA
                )
            p_lm = os.path.join(output_dir, f"{prefix}_02_landmarks.png")
            cv2.imwrite(p_lm, cv2.cvtColor(lm_canvas, cv2.COLOR_RGB2BGR))
            artifacts.append({"type": "landmarks", "path": p_lm})

        # 3. Aligned face
        p_aligned = os.path.join(output_dir, f"{prefix}_03_aligned_face.png")
        cv2.imwrite(p_aligned, cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR))
        artifacts.append({"type": "aligned_face", "path": p_aligned})

        # 4. Anatomical regions overlay
        if region_result.get("regions"):
            reg_canvas = aligned_rgb.copy()
            for r_name, r_info in region_result["regions"].items():
                x1, y1, x2, y2 = r_info["bbox"]
                cv2.rectangle(reg_canvas, (x1, y1), (x2, y2), (0, 212, 255), 1)
                cv2.putText(
                    reg_canvas, r_name, (x1 + 2, max(10, y1 + 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 212, 255), 1, cv2.LINE_AA
                )
            p_reg = os.path.join(output_dir, f"{prefix}_04_anatomical_regions.png")
            cv2.imwrite(p_reg, cv2.cvtColor(reg_canvas, cv2.COLOR_RGB2BGR))
            artifacts.append({"type": "anatomical_regions", "path": p_reg})

        # 5 & 6. Grad-CAM raw heatmap and overlay
        if heatmap is not None:
            h, w = aligned_rgb.shape[:2]
            hm = heatmap if heatmap.shape[:2] == (h, w) else cv2.resize(heatmap, (w, h))
            hm_uint8 = np.uint8(np.clip(hm * 255.0, 0, 255))
            colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)

            p_hm = os.path.join(output_dir, f"{prefix}_05_gradcam_heatmap.png")
            cv2.imwrite(p_hm, colored_bgr)
            artifacts.append({"type": "gradcam_heatmap", "path": p_hm})

            colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
            blended = cv2.addWeighted(aligned_rgb, 1.0 - self.overlay_alpha, colored_rgb, self.overlay_alpha, 0)
            p_ov = os.path.join(output_dir, f"{prefix}_06_gradcam_overlay.png")
            cv2.imwrite(p_ov, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
            artifacts.append({"type": "gradcam_overlay", "path": p_ov})

        # 7. Boundary Sobel gradient magnitude map
        gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        grad_norm = np.uint8(cv2.normalize(grad_mag, None, 0, 255, cv2.NORM_MINMAX))
        p_grad = os.path.join(output_dir, f"{prefix}_07_boundary_gradient.png")
        cv2.imwrite(p_grad, grad_norm)
        artifacts.append({"type": "boundary_gradient", "path": p_grad})

        # 8. 2D FFT log-magnitude spectrum
        fft_img = self.freq_analyzer.compute_log_spectrum_image(aligned_rgb)
        p_fft = os.path.join(output_dir, f"{prefix}_08_fft_spectrum.png")
        cv2.imwrite(p_fft, fft_img)
        artifacts.append({"type": "fft_spectrum", "path": p_fft})

        return artifacts
