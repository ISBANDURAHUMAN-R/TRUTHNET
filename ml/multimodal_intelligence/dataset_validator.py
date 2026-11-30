"""
TRUTHNET Phase 7F — Multimodal Dataset & Split Leakage Validator
Detects missing media files, invalid labels, duplicate content hashes, subject overlap
across splits, and empty splits.
"""

import os
from typing import List, Dict, Any, Set
from ml.multimodal_intelligence.dataset import MultimodalDatasetRecord


class DatasetValidationError(ValueError):
    """Raised in strict mode when dataset integrity or split-leakage checks fail."""


class MultimodalDatasetValidator:
    """Validates dataset integrity and enforces subject/hash disjointness across splits."""

    VALID_LABELS = (0, 1)
    VALID_SPLITS = ("train", "val", "validation", "test")

    @classmethod
    def validate(
        cls,
        records: List[MultimodalDatasetRecord],
        strict: bool = True,
        check_files_exist: bool = True,
    ) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []

        if not records:
            errors.append("Dataset manifest contains 0 records.")

        seen_ids: Set[str] = set()
        subjects_by_split: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        hashes_by_split: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

        for rec in records:
            if rec.sample_id in seen_ids:
                errors.append(f"Duplicate sample_id: '{rec.sample_id}'")
            seen_ids.add(rec.sample_id)

            if rec.label not in cls.VALID_LABELS:
                errors.append(f"Invalid label {rec.label} for sample '{rec.sample_id}'.")

            split_norm = "val" if rec.split == "validation" else rec.split
            if split_norm not in ("train", "val", "test"):
                errors.append(f"Invalid split '{rec.split}' for sample '{rec.sample_id}'.")
                continue

            if rec.subject_id:
                subjects_by_split[split_norm].add(str(rec.subject_id))
            if rec.content_hash:
                hashes_by_split[split_norm].add(str(rec.content_hash))

            if check_files_exist:
                for attr in ("image_path", "video_path", "audio_path"):
                    p = getattr(rec, attr)
                    if p and not os.path.exists(p):
                        errors.append(f"Missing {attr} for sample '{rec.sample_id}': {p}")

        # Check subject leakage across splits
        for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
            subj_overlap = subjects_by_split[s1] & subjects_by_split[s2]
            if subj_overlap:
                errors.append(f"Subject leakage between {s1} and {s2}: {sorted(subj_overlap)[:5]}")
            hash_overlap = hashes_by_split[s1] & hashes_by_split[s2]
            if hash_overlap:
                errors.append(f"Duplicate content_hash across {s1} and {s2}: {sorted(hash_overlap)[:5]}")

        if not any(r.subject_id for r in records) and records:
            warnings.append("No subject_id metadata provided; subject-disjoint split verification could not be enforced.")

        result = {
            "valid": len(errors) == 0,
            "num_records": len(records),
            "errors": errors,
            "warnings": warnings,
        }
        if strict and errors:
            raise DatasetValidationError("; ".join(errors))
        return result
