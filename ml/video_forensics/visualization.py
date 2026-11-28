"""
TRUTHNET Phase 4 — Video Forensic Visualization Engine
Generates traceable PNG charts using OpenCV (no Matplotlib dependency required):
1. Sampling & FAKE Probability Timeline with Anomaly Markers
2. Face-Track Continuity Timeline
3. Sampled Frame Contact Sheet with Timestamps
"""

import os
from typing import Dict, Any, List
import numpy as np
import cv2


class VideoForensicVisualizer:
    """Renders traceable forensic timeline charts and contact sheets via OpenCV."""

    def render_probability_timeline(
        self,
        frame_records: List[Dict[str, Any]],
        anomalies: List[Dict[str, Any]],
        output_path: str
    ) -> str:
        w, h = 900, 320
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)  # Dark graphite background

        pad_l, pad_r, pad_t, pad_b = 65, 30, 40, 50
        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b

        # Axes and grid
        cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (80, 85, 95), 1)
        for pct in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = int(pad_t + plot_h * (1.0 - pct))
            cv2.line(canvas, (pad_l, y), (pad_l + plot_w, y), (45, 48, 55), 1)
            cv2.putText(canvas, f"{pct:.2f}", (10, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1)

        cv2.putText(canvas, "TRUTHNET Frame-Level FAKE Probability Timeline (EfficientNet-B0)", (pad_l, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 235, 240), 1, cv2.LINE_AA)

        if not frame_records:
            cv2.putText(canvas, "No sampled frames available", (pad_l + 20, pad_t + plot_h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, canvas)
            return output_path

        timestamps = [float(r["timestamp_seconds"]) for r in frame_records]
        t_min = min(timestamps)
        t_max = max(timestamps)
        t_span = max(t_max - t_min, 1e-3)

        def t_to_x(t: float) -> int:
            return int(pad_l + ((t - t_min) / t_span) * plot_w)

        # Draw anomaly markers
        for anom in anomalies:
            ax = t_to_x(float(anom["start_timestamp"]))
            cv2.line(canvas, (ax, pad_t), (ax, pad_t + plot_h), (50, 50, 220), 1)

        # Plot usable predictions
        pts = []
        for r in frame_records:
            x = t_to_x(float(r["timestamp_seconds"]))
            fp = r.get("probabilities", {}).get("fake")
            if r.get("inference_status") == "success" and fp is not None:
                y = int(pad_t + plot_h * (1.0 - float(fp)))
                pts.append((x, y))
                color = (60, 60, 245) if r.get("predicted_class_id") == 1 else (80, 210, 120)
                cv2.circle(canvas, (x, y), 4, color, -1)
            else:
                # Missing/skipped marker at bottom axis
                cv2.drawMarker(canvas, (x, pad_t + plot_h - 6), (130, 130, 140), cv2.MARKER_CROSS, 6, 1)

        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (255, 160, 60), 2)

        cv2.putText(canvas, f"Start: {t_min:.2f}s", (pad_l, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 185, 195), 1)
        cv2.putText(canvas, f"End: {t_max:.2f}s", (w - 110, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 185, 195), 1)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
        return output_path

    def render_face_track_continuity(
        self,
        face_tracks: List[Dict[str, Any]],
        duration_seconds: float,
        output_path: str
    ) -> str:
        w = 900
        h = max(200, 70 + len(face_tracks) * 32)
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)

        pad_l, pad_r, pad_t = 110, 30, 45
        plot_w = w - pad_l - pad_r
        t_span = max(float(duration_seconds or 1.0), 1e-3)

        cv2.putText(canvas, "Face Track Continuity (IoU & Center-Distance Association)", (20, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 235, 240), 1, cv2.LINE_AA)

        if not face_tracks:
            cv2.putText(canvas, "No face tracks established", (pad_l, pad_t + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 165, 175), 1)
        else:
            for idx, tr in enumerate(face_tracks):
                y = pad_t + idx * 30
                cv2.putText(canvas, tr["track_id"], (15, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 205, 215), 1)
                cv2.line(canvas, (pad_l, y + 10), (pad_l + plot_w, y + 10), (50, 55, 65), 1)
                for obs in tr.get("observations", []):
                    x = int(pad_l + min(1.0, float(obs["timestamp_seconds"]) / t_span) * plot_w)
                    color = (0, 200, 255) if not obs.get("uncertain") else (0, 140, 255)
                    cv2.circle(canvas, (x, y + 10), 4, color, -1)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, canvas)
        return output_path

    def render_contact_sheet(
        self,
        thumbnails: List[Dict[str, Any]],
        output_path: str
    ) -> str:
        if not thumbnails:
            canvas = np.full((120, 480, 3), 24, dtype=np.uint8)
            cv2.putText(canvas, "No decoded thumbnails available", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 185, 195), 1)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, canvas)
            return output_path

        cols = 4
        rows = (len(thumbnails) + cols - 1) // cols
        tw, th = 200, 150
        sheet = np.full((rows * th, cols * tw, 3), 20, dtype=np.uint8)

        for idx, item in enumerate(thumbnails):
            r, c = divmod(idx, cols)
            y0, x0 = r * th, c * tw
            thumb = cv2.resize(item["rgb"], (tw - 8, th - 28), interpolation=cv2.INTER_AREA)
            thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
            sheet[y0 + 4:y0 + th - 24, x0 + 4:x0 + tw - 4] = thumb_bgr

            label = f"{item['frame_id']} | {item['timestamp']:.2f}s"
            if item.get("fake_prob") is not None:
                label += f" | F:{item['fake_prob']:.2f}"
            cv2.putText(sheet, label, (x0 + 6, y0 + th - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (215, 220, 225), 1, cv2.LINE_AA)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, sheet)
        return output_path
