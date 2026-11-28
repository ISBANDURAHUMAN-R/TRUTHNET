"""
TRUTHNET Phase 5 — Audio Explainability Engine
Generates traceable acoustic evidence visuals (waveform, Log-Mel spectrogram, MFCC heatmap)
without inventing attribution for untrained classifiers.
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np
import cv2


class AudioExplainabilityEngine:
    """Renders acoustic signal visualizations directly from measured DSP arrays."""

    @staticmethod
    def render_waveform(signal_1d: np.ndarray, sample_rate: int, output_path: str) -> str:
        w, h = 900, 240
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        mid_y = h // 2
        cv2.line(canvas, (40, mid_y), (w - 20, mid_y), (60, 65, 75), 1)
        cv2.putText(canvas, f"Waveform (SR={sample_rate} Hz, Duration={len(signal_1d)/max(1, sample_rate):.2f}s)",
                    (40, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 235, 240), 1, cv2.LINE_AA)

        plot_w = w - 60
        if len(signal_1d) > 0:
            step = max(1, len(signal_1d) // plot_w)
            for px in range(plot_w):
                chunk = signal_1d[px * step:(px + 1) * step]
                if len(chunk) == 0:
                    break
                mn = float(np.min(chunk))
                mx = float(np.max(chunk))
                y1 = int(mid_y - mx * (h * 0.35))
                y2 = int(mid_y - mn * (h * 0.35))
                cv2.line(canvas, (40 + px, y1), (40 + px, y2), (255, 160, 60), 1)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
        return output_path

    @staticmethod
    def render_matrix_heatmap(matrix: np.ndarray, title: str, output_path: str) -> str:
        norm = cv2.normalize(matrix, None, 0, 255, cv2.NORM_MINMAX)
        img_u8 = np.uint8(np.flipud(norm))
        colored = cv2.applyColorMap(img_u8, cv2.COLORMAP_INFERNO)
        resized = cv2.resize(colored, (840, 240), interpolation=cv2.INTER_NEAREST)

        canvas = np.full((290, 900, 3), 24, dtype=np.uint8)
        canvas[40:280, 40:880] = resized
        cv2.putText(canvas, title, (40, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 240), 1, cv2.LINE_AA)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
        return output_path
