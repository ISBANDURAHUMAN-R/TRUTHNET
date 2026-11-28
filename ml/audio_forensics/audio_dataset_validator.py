"""
TRUTHNET Phase 5B — Audio Dataset & Speaker-Disjoint Split Validator
Validates audio manifests for label integrity (BONAFIDE=0, SPOOF=1),
file existence, SHA-256 duplicate leakage across splits, and strict
speaker-disjoint partitioning.
"""

import os
import hashlib
from typing import Dict, Any, List, Set

from ml.datasets.dataset_manifest import DatasetManifest, ForensicLabel, ModalityType


def compute_manifest_sha256(manifest_path: str) -> str:
    h = hashlib.sha256()
    with open(manifest_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_audio_manifest(
    manifest_path: str,
    strict_speaker_disjoint: bool = True,
    check_files: bool = True
) -> Dict[str, Any]:
    """
    Validates an audio manifest JSON and returns a structured validation report.
    Refuses unknown labels, missing files (when check_files=True), cross-split
    duplicate SHA-256 hashes, and speaker overlaps when strict_speaker_disjoint=True.
    """
    if not os.path.exists(manifest_path):
        return {
            "valid": False,
            "manifest_path": manifest_path,
            "error": f"Manifest file not found: {manifest_path}",
            "warnings": []
        }

    manifest = DatasetManifest.load_json(manifest_path)
    manifest_sha = compute_manifest_sha256(manifest_path)

    audio_samples = [
        s for s in manifest.samples.values()
        if s.modality in (ModalityType.AUDIO, ModalityType.MULTIMODAL)
    ]

    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    class_counts: Dict[str, Dict[str, int]] = {
        "train": {"BONAFIDE": 0, "SPOOF": 0},
        "val": {"BONAFIDE": 0, "SPOOF": 0},
        "test": {"BONAFIDE": 0, "SPOOF": 0}
    }
    split_speakers: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    split_hashes: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    invalid_splits: List[str] = []
    missing_labels: List[str] = []
    unknown_labels: List[str] = []
    missing_speaker_ids: List[str] = []
    missing_files: List[str] = []
    warnings: List[str] = []

    for s in audio_samples:
        if s.split not in split_counts:
            invalid_splits.append(s.sample_id)
            continue

        split_counts[s.split] += 1

        if s.label is None:
            missing_labels.append(s.sample_id)
        elif s.label not in (ForensicLabel.REAL, ForensicLabel.FAKE):
            unknown_labels.append(s.sample_id)
        else:
            lbl_name = "BONAFIDE" if s.label == ForensicLabel.REAL else "SPOOF"
            class_counts[s.split][lbl_name] += 1

        if not s.subject_id or str(s.subject_id).strip() == "":
            missing_speaker_ids.append(s.sample_id)
        else:
            split_speakers[s.split].add(str(s.subject_id))

        if s.sha256:
            split_hashes[s.split].add(s.sha256)

        if check_files and not os.path.exists(s.file_path):
            missing_files.append(s.sample_id)

    # Speaker overlaps
    spk_tv = sorted(split_speakers["train"].intersection(split_speakers["val"]))
    spk_tt = sorted(split_speakers["train"].intersection(split_speakers["test"]))
    spk_vt = sorted(split_speakers["val"].intersection(split_speakers["test"]))
    has_speaker_overlap = bool(spk_tv or spk_tt or spk_vt)

    # Duplicate SHA-256 overlaps
    dup_tv = sorted(split_hashes["train"].intersection(split_hashes["val"]))
    dup_tt = sorted(split_hashes["train"].intersection(split_hashes["test"]))
    dup_vt = sorted(split_hashes["val"].intersection(split_hashes["test"]))
    has_duplicate_overlap = bool(dup_tv or dup_tt or dup_vt)

    speaker_disjoint_verified = (len(missing_speaker_ids) == 0) and (not has_speaker_overlap)

    if missing_speaker_ids:
        warnings.append(f"{len(missing_speaker_ids)} sample(s) lack speaker/subject IDs; speaker-disjoint split unverified.")
    if has_speaker_overlap:
        warnings.append("Speaker identity overlap detected across train/val/test splits.")
    if has_duplicate_overlap:
        warnings.append("Duplicate audio SHA-256 hashes detected across splits.")

    has_structural_errors = bool(
        len(audio_samples) == 0
        or invalid_splits
        or missing_labels
        or unknown_labels
        or missing_files
        or has_duplicate_overlap
    )
    if strict_speaker_disjoint and (has_speaker_overlap or missing_speaker_ids):
        has_structural_errors = True

    return {
        "valid": not has_structural_errors,
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "total_audio_samples": len(audio_samples),
        "split_sizes": split_counts,
        "class_counts": class_counts,
        "invalid_splits": invalid_splits,
        "missing_labels": missing_labels,
        "unknown_labels": unknown_labels,
        "missing_speaker_ids": missing_speaker_ids,
        "missing_files": missing_files,
        "speaker_disjoint_verified": speaker_disjoint_verified,
        "speaker_overlaps": {
            "train_val": spk_tv,
            "train_test": spk_tt,
            "val_test": spk_vt
        },
        "duplicate_file_overlaps": {
            "train_val": dup_tv,
            "train_test": dup_tt,
            "val_test": dup_vt
        },
        "warnings": warnings
    }
