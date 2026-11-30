"""
TRUTHNET Phase 7F — Multimodal Dataset & Manifest Loader
Loads JSON/JSONL multimodal manifests containing sample provenance, subject IDs,
splits, labels, modality paths or pre-extracted Phase 2–6 reports/features.
"""

import json
import os
import hashlib
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import numpy as np
import torch
from torch.utils.data import Dataset

from ml.multimodal_intelligence.evidence_adapter import EvidenceAdapter
from ml.multimodal_intelligence.feature_encoder import MultimodalFeatureEncoder
from ml.multimodal_intelligence.feature_normalizer import TrainingOnlyFeatureNormalizer


@dataclass
class MultimodalDatasetRecord:
    sample_id: str
    label: int  # 0 = AUTHENTIC, 1 = MANIPULATED
    split: str  # "train", "val", "test"
    subject_id: Optional[str] = None
    source_dataset: Optional[str] = None
    manipulation_type: Optional[str] = None
    content_hash: Optional[str] = None
    image_path: Optional[str] = None
    video_path: Optional[str] = None
    audio_path: Optional[str] = None
    phase3_report: Optional[Dict[str, Any]] = None
    phase4_report: Optional[Dict[str, Any]] = None
    phase5_report: Optional[Dict[str, Any]] = None
    phase6_report: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MultimodalDatasetRecord":
        return cls(
            sample_id=str(raw["sample_id"]),
            label=int(raw["label"]),
            split=str(raw.get("split", "train")).lower(),
            subject_id=raw.get("subject_id"),
            source_dataset=raw.get("source_dataset"),
            manipulation_type=raw.get("manipulation_type"),
            content_hash=raw.get("content_hash"),
            image_path=raw.get("image_path"),
            video_path=raw.get("video_path"),
            audio_path=raw.get("audio_path"),
            phase3_report=raw.get("phase3_report"),
            phase4_report=raw.get("phase4_report"),
            phase5_report=raw.get("phase5_report"),
            phase6_report=raw.get("phase6_report"),
            provenance=raw.get("provenance", {}),
        )


def load_manifest_records(manifest_path: str) -> tuple[List[MultimodalDatasetRecord], str]:
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with open(manifest_path, "rb") as fb:
        manifest_hash = hashlib.sha256(fb.read()).hexdigest()

    with open(manifest_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        if not text:
            return [], manifest_hash
        if manifest_path.lower().endswith(".jsonl"):
            raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            parsed = json.loads(text)
            raw_items = parsed.get("records", parsed) if isinstance(parsed, dict) else parsed

    return [MultimodalDatasetRecord.from_dict(item) for item in raw_items], manifest_hash


class MultimodalManifestDataset(Dataset):
    """PyTorch Dataset converting MultimodalDatasetRecords into encoded feature items."""

    def __init__(
        self,
        records: List[MultimodalDatasetRecord],
        max_video_frames: int = 64,
        normalizers: Optional[Dict[str, TrainingOnlyFeatureNormalizer]] = None,
    ):
        self.records = list(records)
        self.max_video_frames = max_video_frames
        self.normalizers = normalizers or {}
        self.encoded_items: List[Dict[str, Any]] = []

        for rec in self.records:
            bundle = EvidenceAdapter.build_bundle(
                sample_id=rec.sample_id,
                phase3_report=rec.phase3_report,
                phase4_report=rec.phase4_report,
                phase5_report=rec.phase5_report,
                phase6_report=rec.phase6_report,
            )
            enc = MultimodalFeatureEncoder.encode_bundle(bundle, max_video_frames=max_video_frames)
            enc["label"] = rec.label
            enc["source_dataset"] = rec.source_dataset or "unknown"
            enc["manipulation_type"] = rec.manipulation_type or "unknown"
            self.encoded_items.append(enc)

        if self.normalizers:
            self.apply_normalizers(self.normalizers)

    def apply_normalizers(self, normalizers: Dict[str, TrainingOnlyFeatureNormalizer]) -> None:
        self.normalizers = normalizers
        if not self.encoded_items:
            return
        for mod, norm in normalizers.items():
            if not norm.fitted:
                continue
            feats = np.stack([item["features"][mod] for item in self.encoded_items], axis=0)
            masks = np.stack([item["feature_masks"][mod] for item in self.encoded_items], axis=0)
            normed, out_masks = norm.transform(feats, valid_mask=masks)
            for idx, item in enumerate(self.encoded_items):
                item["features"][mod] = normed[idx]
                item["feature_masks"][mod] = out_masks[idx]

    def __len__(self) -> int:
        return len(self.encoded_items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.encoded_items[idx]


def collate_multimodal_batch(items: List[Dict[str, Any]], device: str = "cpu") -> Dict[str, Any]:
    batch = MultimodalFeatureEncoder.to_torch_batch(items, device=device)
    batch["labels"] = torch.tensor([int(item["label"]) for item in items], dtype=torch.long, device=device)
    batch["sample_ids"] = [item["sample_id"] for item in items]
    batch["source_datasets"] = [item.get("source_dataset", "unknown") for item in items]
    return batch
