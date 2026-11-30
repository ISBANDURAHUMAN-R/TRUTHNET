import json
import os
import subprocess
import sys
import tempfile
import pytest

from ml.multimodal_intelligence.dataset import load_manifest_records
from ml.multimodal_intelligence.dataset_validator import MultimodalDatasetValidator, DatasetValidationError


def _make_manifest(path: str, leak_subject: bool = False):
    records = []
    for i in range(12):
        split = "train" if i < 8 else "val"
        label = i % 2
        subj = "shared_subj" if (leak_subject and i in (0, 8)) else f"subj_{i}"
        p_fake = 0.85 if label == 1 else 0.15
        records.append({
            "sample_id": f"s_{i}",
            "subject_id": subj,
            "source_dataset": "synthetic_smoke",
            "label": label,
            "split": split,
            "phase3_report": {
                "analysis_status": "completed",
                "faces_detected": 1,
                "classifier_output": {"probabilities": {"REAL": 1.0 - p_fake, "FAKE": p_fake}},
                "artifact_metrics": {"boundary": {"boundary_discontinuity_score": p_fake * 0.5}},
                "quality_assessment": {"overall_quality_score": 0.9},
            },
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f)


def test_dataset_validator_detects_subject_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        m_path = os.path.join(tmp, "leaky.json")
        _make_manifest(m_path, leak_subject=True)
        recs, _ = load_manifest_records(m_path)
        with pytest.raises(DatasetValidationError):
            MultimodalDatasetValidator.validate(recs, strict=True, check_files_exist=False)


def test_train_multimodal_cli_validate_and_smoke_test():
    with tempfile.TemporaryDirectory() as tmp:
        m_path = os.path.join(tmp, "manifest.json")
        out_dir = os.path.join(tmp, "run")
        _make_manifest(m_path, leak_subject=False)

        res_val = subprocess.run(
            [
                sys.executable, "scripts/train_multimodal.py",
                "--config", "experiments/configs/multimodal_fusion.yaml",
                "--manifest", m_path,
                "--validate-only",
            ],
            capture_output=True, text=True, check=True,
        )
        assert '"valid": true' in res_val.stdout

        res_smoke = subprocess.run(
            [
                sys.executable, "scripts/train_multimodal.py",
                "--config", "experiments/configs/multimodal_fusion.yaml",
                "--manifest", m_path,
                "--output", out_dir,
                "--smoke-test",
            ],
            capture_output=True, text=True, check=True,
        )
        assert os.path.exists(os.path.join(out_dir, "best_multimodal.pt"))
        assert '"epochs_completed": 2' in res_smoke.stdout
