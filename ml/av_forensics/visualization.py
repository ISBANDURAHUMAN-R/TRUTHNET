"""
TRUTHNET Phase 6 — Audio-Video Synchronization Visualizations
Renders PNG artifacts via OpenCV using only actual measured signals.
Skips plots cleanly when corresponding data is unavailable.
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np
import cv2


class AVForensicVisualizer:
    """Generates traceable AV synchronization PNG plots via OpenCV."""

    @staticmethod
    def render_speech_vs_mouth(
        audio_ts: List[float],
        audio_act: List[float],
        visual_ts: List[float],
        visual_motion: List[float],
        track_id: str,
        output_path: str
    ) -> Optional[str]:
        if not audio_ts or not visual_ts:
            return None

        w, h = 900, 320
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        pad_l, pad_r, pad_t, pad_b = 60, 30, 45, 45
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (80, 85, 95), 1)
        cv2.putText(canvas, f"Audio Speech Activity (Orange) vs Mouth Opening ({track_id}, Cyan)",
                    (pad_l, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 240), 1, cv2.LINE_AA)

        t_min = min(min(audio_ts), min(visual_ts))
        t_max = max(max(audio_ts), max(visual_ts))
        t_span = max(t_max - t_min, 1e-3)

        def draw_series(ts, vals, color):
            arr = np.asarray(vals, dtype=float)
            mn, mx = float(np.min(arr)), float(np.max(arr))
            rng = max(mx - mn, 1e-6)
            pts = []
            for t, v in zip(ts, arr):
                x = int(pad_l + ((t - t_min) / t_span) * pw)
                y = int(pad_t + ph - ((v - mn) / rng) * ph)
                pts.append((x, y))
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], color, 2)

        draw_series(audio_ts, audio_act, (60, 165, 255))
        draw_series(visual_ts, visual_motion, (255, 210, 0))

        cv2.putText(canvas, f"{t_min:.2f}s", (pad_l, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1)
        cv2.putText(canvas, f"{t_max:.2f}s", (w - 80, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
        return output_path

    @staticmethod
    def render_cross_correlation_curve(
        lag_curve: Dict[str, List[float]],
        best_offset: Optional[float],
        track_id: str,
        output_path: str
    ) -> Optional[str]:
        offsets = lag_curve.get("offsets_seconds", [])
        corrs = lag_curve.get("correlations", [])
        if len(offsets) < 2:
            return None

        w, h = 800, 300
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        pad_l, pad_r, pad_t, pad_b = 60, 30, 45, 45
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (80, 85, 95), 1)
        cv2.putText(canvas, f"Cross-Correlation vs Temporal Offset ({track_id}, peak={best_offset}s)",
                    (pad_l, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 235, 240), 1, cv2.LINE_AA)

        o_min, o_max = min(offsets), max(offsets)
        o_span = max(o_max - o_min, 1e-3)
        pts = []
        for o, c in zip(offsets, corrs):
            x = int(pad_l + ((o - o_min) / o_span) * pw)
            y = int(pad_t + ph * (1.0 - (max(-1.0, min(1.0, c)) + 1.0) / 2.0))
            pts.append((x, y))
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (100, 220, 120), 2)

        # Zero-offset reference line
        zx = int(pad_l + ((0.0 - o_min) / o_span) * pw)
        if pad_l <= zx <= pad_l + pw:
            cv2.line(canvas, (zx, pad_t), (zx, pad_t + ph), (120, 120, 140), 1)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
        return output_path
