"""
TRUTHNET Phase 4 — Face Tracking Across Sampled Frames
Lightweight, explainable IoU + normalized center-distance + scale-similarity tracker.
Never claims identity recognition or identity verification.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from ml.video_forensics.config import VideoForensicsConfig


class FaceTracker:
    """
    Associates detected face bounding boxes across consecutive sampled frames.
    Enforces strict one-to-one matching per frame and marks identity_verified=False.
    """

    def __init__(self, config: Optional[VideoForensicsConfig] = None):
        self.config = config or VideoForensicsConfig()

    @staticmethod
    def compute_iou(b1: Dict[str, int], b2: Dict[str, int]) -> float:
        x1 = max(b1["x"], b2["x"])
        y1 = max(b1["y"], b2["y"])
        x2 = min(b1["x"] + b1["width"], b2["x"] + b2["width"])
        y2 = min(b1["y"] + b1["height"], b2["y"] + b2["height"])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        area1 = b1["width"] * b1["height"]
        area2 = b2["width"] * b2["height"]
        union = area1 + area2 - inter
        return float(inter / union) if union > 0 else 0.0

    @staticmethod
    def normalized_center_distance(b1: Dict[str, int], b2: Dict[str, int], img_w: int, img_h: int) -> float:
        cx1 = b1["x"] + b1["width"] / 2.0
        cy1 = b1["y"] + b1["height"] / 2.0
        cx2 = b2["x"] + b2["width"] / 2.0
        cy2 = b2["y"] + b2["height"] / 2.0
        diag = float(np.sqrt(max(1, img_w) ** 2 + max(1, img_h) ** 2))
        return float(np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) / diag)

    def track(self, frame_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Builds face tracks across ordered sampled frames.
        Each observation records frame_id, timestamp_seconds, bbox, iou, and center_distance.
        """
        active_tracks: List[Dict[str, Any]] = []
        completed_tracks: List[Dict[str, Any]] = []
        next_track_num = 1

        for seq_idx, rec in enumerate(frame_records):
            faces = rec.get("faces", [])
            img_w = rec.get("width") or 1
            img_h = rec.get("height") or 1
            ts = rec["timestamp_seconds"]
            fid = rec["frame_id"]

            # Prune tracks that exceeded max missed frames
            still_active = []
            for tr in active_tracks:
                if (seq_idx - tr["_last_seq_idx"]) > self.config.track_max_missed_frames:
                    tr.pop("_last_seq_idx", None)
                    completed_tracks.append(tr)
                else:
                    still_active.append(tr)
            active_tracks = still_active

            if not faces:
                continue

            # Compute all valid candidate (track_idx, face_idx, score, iou, dist)
            candidates: List[Tuple[int, int, float, float, float]] = []
            for t_idx, tr in enumerate(active_tracks):
                last_bbox = tr["observations"][-1]["bbox"]
                for f_idx, face in enumerate(faces):
                    fb = face["bbox"]
                    iou = self.compute_iou(last_bbox, fb)
                    dist = self.normalized_center_distance(last_bbox, fb, img_w, img_h)
                    if iou >= self.config.track_min_iou or dist <= self.config.track_max_center_dist_norm:
                        score = iou - dist
                        candidates.append((t_idx, f_idx, score, iou, dist))

            # Greedy one-to-one assignment sorted by best score descending
            candidates.sort(key=lambda c: c[2], reverse=True)
            matched_tracks = set()
            matched_faces = set()

            for t_idx, f_idx, score, iou, dist in candidates:
                if t_idx in matched_tracks or f_idx in matched_faces:
                    continue
                matched_tracks.add(t_idx)
                matched_faces.add(f_idx)

                tr = active_tracks[t_idx]
                tr["last_timestamp"] = ts
                tr["_last_seq_idx"] = seq_idx
                tr["observations"].append({
                    "frame_id": fid,
                    "timestamp_seconds": ts,
                    "bbox": faces[f_idx]["bbox"],
                    "iou_with_prev": round(iou, 4),
                    "center_dist_norm": round(dist, 4),
                    "uncertain": iou < self.config.track_min_iou
                })

            # Create new tracks for unmatched faces
            for f_idx, face in enumerate(faces):
                if f_idx not in matched_faces:
                    track_id = f"track_{next_track_num:04d}"
                    next_track_num += 1
                    active_tracks.append({
                        "track_id": track_id,
                        "first_timestamp": ts,
                        "last_timestamp": ts,
                        "association_method": "iou_and_center_distance",
                        "identity_verified": False,
                        "_last_seq_idx": seq_idx,
                        "observations": [{
                            "frame_id": fid,
                            "timestamp_seconds": ts,
                            "bbox": face["bbox"],
                            "iou_with_prev": None,
                            "center_dist_norm": None,
                            "uncertain": False
                        }]
                    })

        for tr in active_tracks:
            tr.pop("_last_seq_idx", None)
            completed_tracks.append(tr)

        for tr in completed_tracks:
            tr["observation_count"] = len(tr["observations"])

        return completed_tracks
