"""
TRUTHNET Phase 7F — Multimodal Training CLI
Supports config-driven training, strict manifest validation (--validate-only),
small-fixture CPU smoke training (--smoke-test), and checkpoint resume (--resume).
"""

import argparse
import json
import os
import sys
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.multimodal_intelligence.dataset import load_manifest_records, MultimodalManifestDataset
from ml.multimodal_intelligence.dataset_validator import MultimodalDatasetValidator
from ml.multimodal_intelligence.training_engine import MultimodalTrainingEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Train TRUTHNET Phase 7 multimodal fusion model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training configuration.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to JSON/JSONL dataset manifest.")
    parser.add_argument("--device", type=str, default="cpu", help="Execution device (cpu, cuda, auto).")
    parser.add_argument("--output", type=str, default="experiments/multimodal_run", help="Output directory.")
    parser.add_argument("--validate-only", action="store_true", help="Validate dataset manifest and exit.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a short 2-epoch CPU smoke training pass.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume training.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    arch_cfg = cfg.get("model", {"architecture": "reliability_aware_fusion"})
    train_cfg = cfg.get("training", {"epochs": 10, "batch_size": 16, "learning_rate": 1e-3})

    if args.smoke_test:
        train_cfg["epochs"] = min(int(train_cfg.get("epochs", 2)), 2)

    records, manifest_hash = load_manifest_records(args.manifest)
    val_report = MultimodalDatasetValidator.validate(records, strict=True, check_files_exist=False)

    if args.validate_only:
        print(json.dumps({"validation": val_report, "manifest_hash": manifest_hash}, indent=2))
        return 0

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split in ("val", "validation")]
    if not train_recs:
        raise ValueError("Manifest contains no 'train' split records.")

    train_ds = MultimodalManifestDataset(train_recs)
    val_ds = MultimodalManifestDataset(val_recs) if val_recs else None

    engine = MultimodalTrainingEngine(arch_config=arch_cfg, train_config=train_cfg, device=args.device)
    result = engine.fit(
        train_dataset=train_ds,
        val_dataset=val_ds,
        output_dir=args.output,
        manifest_hash=manifest_hash,
        resume_checkpoint=args.resume,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
