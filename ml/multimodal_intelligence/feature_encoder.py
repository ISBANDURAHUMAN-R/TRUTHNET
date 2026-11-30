"""
TRUTHNET Phase 7 — Multimodal Feature Encoder
Assembles fixed-dimension modality feature vectors, validity masks, and quality vectors
from MultimodalFeatureBundle for downstream cross-modal attention and fusion models.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import torch

from ml.multimodal_intelligence.schemas import MultimodalFeatureBundle, ModalityEvidence
from ml.multimodal_intelligence.modality_registry import ModalityRegistry


IMAGE_FORENSIC_KEYS: Tuple[str, ...] = (
    "faces_detected",
    "boundary_discontinuity_score",
    "high_frequency_ratio",
    "texture_disparity",
    "blur_laplacian_var",
    "brightness_mean",
    "quality_score",
    "prob_authentic",
    "prob_manipulated",
)

VIDEO_FORENSIC_KEYS: Tuple[str, ...] = (
    "analyzed_frames_count",
    "anomaly_count",
    "mean_fake_probability",
    "std_fake_probability",
    "max_frame_delta",
    "face_track_count",
    "skipped_frame_ratio",
    "duration_seconds",
)

AUDIO_FORENSIC_KEYS: Tuple[str, ...] = (
    "analyzed_segments",
    "artifact_count",
    "spectral_centroid_mean",
    "spectral_rolloff_mean",
    "zero_crossing_rate_mean",
    "hf_energy_ratio",
    "rms_mean",
    "silence_ratio",
    "clipping_ratio",
    "snr_estimate_db",
    "prob_authentic",
    "prob_manipulated",
)

SYNC_FORENSIC_KEYS: Tuple[str, ...] = (
    "peak_correlation",
    "estimated_offset_seconds",
    "abs_offset_seconds",
    "speech_activity_ratio",
    "track_count",
    "cross_modal_evidence_count",
    "fusion_confidence",
)


def _extract_ordered_vector(
    evidence: ModalityEvidence,
    keys: Tuple[str, ...],
) -> Tuple[np.ndarray, np.ndarray]:
    merged: Dict[str, Any] = {}
    merged.update(evidence.forensic_measurements)
    merged.update(evidence.quality_measurements)
    if evidence.model_probabilities:
        merged["prob_authentic"] = evidence.model_probabilities.get("authentic")
        merged["prob_manipulated"] = evidence.model_probabilities.get("manipulated")

    vals = np.zeros(len(keys), dtype=np.float32)
    mask = np.zeros(len(keys), dtype=bool)

    if not evidence.is_available:
        return vals, mask

    for idx, k in enumerate(keys):
        v = merged.get(k)
        if v is not None and np.isfinite(float(v)):
            vals[idx] = float(v)
            mask[idx] = True
    return vals, mask


class MultimodalFeatureEncoder:
    """Converts a MultimodalFeatureBundle into structured numpy/torch feature dictionaries."""

    MODALITY_SPECS: Dict[str, Tuple[str, ...]] = {
        "image": IMAGE_FORENSIC_KEYS,
        "video": VIDEO_FORENSIC_KEYS,
        "audio": AUDIO_FORENSIC_KEYS,
        "synchronization": SYNC_FORENSIC_KEYS,
    }

    @classmethod
    def encode_bundle(cls, bundle: MultimodalFeatureBundle, max_video_frames: int = 64) -> Dict[str, Any]:
        availability = bundle.availability_summary()
        modality_mask = ModalityRegistry.build_binary_mask(availability)

        img_vec, img_mask = _extract_ordered_vector(bundle.image, IMAGE_FORENSIC_KEYS)
        vid_vec, vid_mask = _extract_ordered_vector(bundle.video, VIDEO_FORENSIC_KEYS)
        aud_vec, aud_mask = _extract_ordered_vector(bundle.audio, AUDIO_FORENSIC_KEYS)
        sync_vec, sync_mask = _extract_ordered_vector(bundle.synchronization, SYNC_FORENSIC_KEYS)

        # Video temporal sequence (T, 4)
        seq = bundle.video.temporal_sequence or []
        ts = bundle.video.temporal_timestamps or []
        t_mask = bundle.video.temporal_mask or []

        seq_len = min(len(seq), max_video_frames)
        temporal_arr = np.zeros((max_video_frames, 4), dtype=np.float32)
        temporal_ts = np.zeros(max_video_frames, dtype=np.float32)
        temporal_valid = np.zeros(max_video_frames, dtype=bool)

        if seq_len > 0 and bundle.video.is_available:
            temporal_arr[:seq_len] = np.asarray(seq[:seq_len], dtype=np.float32)
            temporal_ts[:seq_len] = np.asarray(ts[:seq_len], dtype=np.float32)
            temporal_valid[:seq_len] = np.asarray(t_mask[:seq_len], dtype=bool)

        return {
            "sample_id": bundle.sample_id,
            "availability": availability,
            "modality_mask": modality_mask,
            "features": {
                "image": img_vec,
                "video": vid_vec,
                "audio": aud_vec,
                "synchronization": sync_vec,
            },
            "feature_masks": {
                "image": img_mask,
                "video": vid_mask,
                "audio": aud_mask,
                "synchronization": sync_mask,
            },
            "temporal": {
                "sequence": temporal_arr,
                "timestamps": temporal_ts,
                "valid_mask": temporal_valid,
                "length": seq_len,
            },
            "provenance": bundle.provenance,
        }

    @classmethod
    def to_torch_batch(cls, encoded_list: List[Dict[str, Any]], device: str = "cpu") -> Dict[str, Any]:
        if not encoded_list:
            raise ValueError("Cannot collate an empty batch of encoded multimodal features.")

        def _stack(key: str) -> torch.Tensor:
            arr = np.stack([item["features"][key] for item in encoded_list], axis=0)
            return torch.tensor(arr, dtype=torch.float32, device=device)

        def _stack_mask(key: str) -> torch.Tensor:
            arr = np.stack([item["feature_masks"][key] for item in encoded_list], axis=0)
            return torch.tensor(arr, dtype=torch.bool, device=device)

        mod_mask = torch.tensor(
            [
                [
                    item["modality_mask"]["image"],
                    item["modality_mask"]["video"],
                    item["modality_mask"]["audio"],
                    item["modality_mask"]["synchronization"],
                ]
                for item in encoded_list
            ],
            dtype=torch.float32,
            device=device,
        )

        temporal_seq = torch.tensor(
            np.stack([item["temporal"]["sequence"] for item in encoded_list], axis=0),
            dtype=torch.float32,
            device=device,
        )
        temporal_ts = torch.tensor(
            np.stack([item["temporal"]["timestamps"] for item in encoded_list], axis=0),
            dtype=torch.float32,
            device=device,
        )
        temporal_mask = torch.tensor(
            np.stack([item["temporal"]["valid_mask"] for item in encoded_list], axis=0),
            dtype=torch.bool,
            device=device,
        )

        return {
            "features": {k: _stack(k) for k in ("image", "video", "audio", "synchronization")},
            "feature_masks": {k: _stack_mask(k) for k in ("image", "video", "audio", "synchronization")},
            "modality_mask": mod_mask,
            "temporal": {
                "sequence": temporal_seq,
                "timestamps": temporal_ts,
                "valid_mask": temporal_mask,
            },
        }
