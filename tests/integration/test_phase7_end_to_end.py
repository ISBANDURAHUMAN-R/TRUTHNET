import json
import os
import subprocess
import sys
import tempfile
import cv2
import numpy as np

from ml.multimodal_intelligence.dataset import load_manifest_records, MultimodalManifestDataset
from ml.multimodal_intelligence.training_engine import MultimodalTrainingEngine
from ml.multimodal_intelligence.pipeline import MultimodalIntelligencePipeline


def test_end_to_end_trained_multimodal_pipeline_and_cli():
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Create a tiny synthetic manifest and train a smoke checkpoint
        m_path = os.path.join(tmp, "manifest.json")
        ckpt_dir = os.path.join(tmp, "ckpt")
        out_dir = os.path.join(tmp, "analysis_out")
        img_path = os.path.join(tmp, "face.png")
        cv2.imwrite(img_path, np.full((64, 64, 3), 128, dtype=np.uint8))

        records = []
        for i in range(8):
            label = i % 2
            p_fake = 0.85 if label == 1 else 0.15
            records.append({
                "sample_id": f"e2e_{i}",
                "subject_id": f"sub_{i}",
                "label": label,
                "split": "train" if i < 6 else "val",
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
            arch_config={"architecture": "reliability_aware_fusion", "embed_dim": 32, "num_heads": 4, "dropout_rate": 0.0},
            train_config={"epochs": 3, "batch_size": 4, "learning_rate": 1e-2, "seed": 42},
        )
        tr_res = eng.fit(tr_ds, va_ds, output_dir=ckpt_dir, manifest_hash=m_hash)
        ckpt_path = tr_res["best_checkpoint"]

        # 2. Run pipeline with trained checkpoint and reports
        pipe = MultimodalIntelligencePipeline(checkpoint_path=ckpt_path, device="cpu")
        report = pipe.analyze(
            phase3_report=records[0]["phase3_report"],
            output_dir=out_dir,
        )
        assert report["learned_fusion_result"]["inference_status"] == "success"
        assert report["attribution"]["modality_ablation"]["status"] == "completed"
        assert os.path.exists(os.path.join(out_dir, "multimodal_forensic_report.json"))
        assert os.path.exists(os.path.join(out_dir, "modality_attribution.png"))

        # 3. Verify analyze_multimodal.py --help and CLI execution
        subprocess.run([sys.executable, "scripts/analyze_multimodal.py", "--help"], capture_output=True, check=True)
        cli_res = subprocess.run(
            [
                sys.executable, "scripts/analyze_multimodal.py",
                "--image", img_path,
                "--checkpoint", ckpt_path,
                "--output", os.path.join(tmp, "cli_out"),
            ],
            capture_output=True, text=True, check=True,
        )
        parsed = json.loads(cli_res.stdout)
        assert parsed["phase"] == 7
        assert "report_sha256" in parsed["integrity"]
