"""
TRUTHNET Phase 7F — Multimodal Evaluation CLI
Evaluates a trained multimodal checkpoint strictly on held-out validation/test splits.
Never allows 'train' split evaluation to be mislabeled as held-out evaluation.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.multimodal_intelligence.dataset import load_manifest_records, MultimodalManifestDataset
from ml.multimodal_intelligence.evaluator import MultimodalEvaluator


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate TRUTHNET Phase 7 multimodal checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained multimodal checkpoint (.pt).")
    parser.add_argument("--manifest", type=str, required=True, help="Path to JSON/JSONL dataset manifest.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "validation", "test"], help="Held-out split to evaluate.")
    parser.add_argument("--device", type=str, default="cpu", help="Execution device (cpu, cuda, auto).")
    parser.add_argument("--output", type=str, default="experiments/multimodal_eval", help="Output directory for JSON/CSV.")
    args = parser.parse_args()

    records, _ = load_manifest_records(args.manifest)
    target_splits = ("val", "validation") if args.split in ("val", "validation") else ("test",)
    eval_recs = [r for r in records if r.split in target_splits]
    if not eval_recs:
        raise ValueError(f"No records found in manifest for split '{args.split}'.")

    ds = MultimodalManifestDataset(eval_recs)
    evaluator = MultimodalEvaluator(checkpoint_path=args.checkpoint, device=args.device)
    report = evaluator.evaluate(ds, split_name=args.split, output_dir=args.output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
