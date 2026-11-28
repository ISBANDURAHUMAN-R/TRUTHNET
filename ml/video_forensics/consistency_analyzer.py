"""
TRUTHNET Phase 4 — Consistency Analyzer
Computes prediction consistency, face geometry consistency across tracks,
and detection continuity metrics across sampled video frames.
"""

from typing import Dict, Any, List
import numpy as np


class ConsistencyAnalyzer:
    """Measures temporal stability across predictions, face geometry, and detection continuity."""

    def analyze_prediction_consistency(self, frame_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        usable = [
            r for r in frame_records
            if r.get("inference_status") == "success" and r["probabilities"].get("fake") is not None
        ]

        if len(usable) < 2:
            return {
                "status": "insufficient_frames",
                "usable_prediction_count": len(usable),
                "transition_count": 0,
                "mean_abs_fake_prob_delta": None,
                "max_abs_fake_prob_delta": None,
                "prob_deltas": []
            }

        fake_probs = [float(r["probabilities"]["fake"]) for r in usable]
        classes = [int(r["predicted_class_id"]) for r in usable]

        transitions = sum(1 for i in range(1, len(classes)) if classes[i] != classes[i - 1])
        deltas = [abs(fake_probs[i] - fake_probs[i - 1]) for i in range(1, len(fake_probs))]

        delta_records = []
        for i in range(1, len(usable)):
            delta_records.append({
                "from_frame_id": usable[i - 1]["frame_id"],
                "to_frame_id": usable[i]["frame_id"],
                "from_timestamp": usable[i - 1]["timestamp_seconds"],
                "to_timestamp": usable[i]["timestamp_seconds"],
                "abs_fake_prob_delta": round(deltas[i - 1], 4),
                "class_changed": classes[i] != classes[i - 1]
            })

        return {
            "status": "success",
            "usable_prediction_count": len(usable),
            "transition_count": transitions,
            "mean_abs_fake_prob_delta": round(float(np.mean(deltas)), 4),
            "max_abs_fake_prob_delta": round(float(np.max(deltas)), 4),
            "prob_deltas": delta_records
        }

    def analyze_geometry_consistency(
        self,
        face_tracks: List[Dict[str, Any]],
        img_w: int,
        img_h: int
    ) -> Dict[str, Any]:
        diag = float(np.sqrt(max(1, img_w) ** 2 + max(1, img_h) ** 2))
        track_summaries = []

        for tr in face_tracks:
            obs = tr.get("observations", [])
            if len(obs) < 2:
                track_summaries.append({
                    "track_id": tr["track_id"],
                    "observation_count": len(obs),
                    "mean_center_displacement_norm": None,
                    "max_center_displacement_norm": None,
                    "scale_change_std": None,
                    "aspect_ratio_std": None
                })
                continue

            disps = []
            scales = []
            aspects = []
            for i, o in enumerate(obs):
                b = o["bbox"]
                area = max(1, b["width"] * b["height"])
                scales.append(float(np.sqrt(area) / diag))
                aspects.append(float(b["width"] / max(1, b["height"])))
                if i > 0:
                    pb = obs[i - 1]["bbox"]
                    cx1, cy1 = pb["x"] + pb["width"] / 2.0, pb["y"] + pb["height"] / 2.0
                    cx2, cy2 = b["x"] + b["width"] / 2.0, b["y"] + b["height"] / 2.0
                    disps.append(float(np.sqrt((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) / diag))

            track_summaries.append({
                "track_id": tr["track_id"],
                "observation_count": len(obs),
                "mean_center_displacement_norm": round(float(np.mean(disps)), 4),
                "max_center_displacement_norm": round(float(np.max(disps)), 4),
                "scale_change_std": round(float(np.std(scales)), 4),
                "aspect_ratio_std": round(float(np.std(aspects)), 4)
            })

        return {
            "status": "success" if track_summaries else "no_tracks",
            "track_count": len(track_summaries),
            "tracks": track_summaries
        }

    def analyze_detection_continuity(self, frame_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(frame_records)
        if total == 0:
            return {"status": "empty", "face_present_frames": 0, "face_absent_frames": 0, "detection_gaps": []}

        present = sum(1 for r in frame_records if len(r.get("faces", [])) > 0)
        absent = total - present

        gaps = []
        in_gap = False
        gap_start = None
        gap_frames: List[str] = []

        for r in frame_records:
            has_face = len(r.get("faces", [])) > 0
            if not has_face:
                if not in_gap:
                    in_gap = True
                    gap_start = r["timestamp_seconds"]
                    gap_frames = [r["frame_id"]]
                else:
                    gap_frames.append(r["frame_id"])
            else:
                if in_gap:
                    gaps.append({
                        "start_timestamp": gap_start,
                        "end_timestamp": r["timestamp_seconds"],
                        "missed_frame_ids": gap_frames,
                        "gap_length": len(gap_frames)
                    })
                    in_gap = False

        if in_gap:
            gaps.append({
                "start_timestamp": gap_start,
                "end_timestamp": frame_records[-1]["timestamp_seconds"],
                "missed_frame_ids": gap_frames,
                "gap_length": len(gap_frames)
            })

        return {
            "status": "success",
            "total_sampled_frames": total,
            "face_present_frames": present,
            "face_absent_frames": absent,
            "continuity_ratio": round(present / total, 4),
            "detection_gaps": gaps
        }
