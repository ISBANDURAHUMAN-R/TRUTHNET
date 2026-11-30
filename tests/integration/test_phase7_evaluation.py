import json
import os
import subprocess
import sys
import tempfile
import numpy as np
import pytest

from ml.multimodal_intelligence.dataset import load_manifest_records, MultimodalManifestDataset
from ml.multimodal_intelligence.training_engine import MultimodalTrainingEngine
from ml.multimodal_intelligence.evaluator import MultimodalEvaluator, compute_classification_metrics


def test_single_class_metrics_and_train_split_rejection():
    m = compute_classification_metrics(np.array([1, 1, 1]), np.array([[0.2, 0.8], [0.3, 0.7], [0.1, 0.9]]))
    assert m["roc_auc"] is None
    assert m["pr_auc"] is None
    assert len(m["unavailable_metric_reasons"]) > 0


def test_evaluate_multimodal_pipeline_and_cli():
    with tempfile.TemporaryDirectory() as tmp:
        m_path = os.path.join(tmp, "manifest.json")
        train_out = os.path.join(tmp, "train_out")
        eval_out = os.path.join(tmp, "eval_out")

        records = []
        for i in range(14):
            split = "train" if i < 8 else ("val" if i < 10 else "test")
            label = i % 2
            p_fake = 0.9 if label == 1 else 0.1
            records.append({
                "sample_id": f"e_{i}",
                "subject_id": f"esub_{i}",
                "source_dataset": "synthetic_eval",
                "label": label,
                "split": split,
                "phase3_report": {
                    "analysis_status": "completed",
                    "faces_detected": 1,
                    "classifier_output": {"probabilities": {"REAL": 1.0 - p_fake, "FAKE": p_fake}},
                    "quality_assessment": {"overall_quality_score": 0.9},
                },
            })
        with open(m_path, "w", encoding="utf-8") as f:
            json.dump({"records": records}, f)

        recs, m_hash = load_manifest_records(m_path)
        tr_ds = MultimodalManifestDataset([r for r in recs if r.split == "train"])
        va_ds = MultimodalManifestDataset([r for r in recs if r.split == "val"])
        eng = MultimodalTrainingEngine(
            arch_config={"architecture": "baseline_mlp", "hidden_dim": 32, "dropout_rate": 0.0},
            train_config={"epochs": 3, "batch_size": 4, "learning_rate": 1e-2, "seed": 42},
        )
        tr_res = eng.fit(tr_ds, va_ds, output_dir=train_out, manifest_hash=m_hash)
        ckpt_path = tr_res["best_checkpoint"]

        evaluator = MultimodalEvaluator(ckpt_path)
        with pytest.raises(ValueError):
            evaluator.evaluate(tr_ds, split_name="train")

        res_cli = subprocess.run(
            [
                sys.executable, "scripts/evaluate_multimodal.py",
                "--checkpoint", ckpt_path,
                "--manifest", m_path,
                "--split", "test",
                "--output", eval_out,
            ],
            capture_output=True, text=True, check=True,
        )
        assert os.path.exists(os.path.join(eval_out, "eval_test.json"))
        assert os.path.exists(os.path.join(eval_out, "predictions_test.csv"))
        assert '"split": "test"' in res_cli.stdout
