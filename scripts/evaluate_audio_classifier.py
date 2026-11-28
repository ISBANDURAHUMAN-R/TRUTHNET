"""
TRUTHNET Phase 5B — Audio Classifier Evaluation CLI
Evaluates a trained LogMelAudioCNN checkpoint on a held-out split (default: test),
computes EER, ROC-AUC, PR-AUC, F1, Confusion Matrix, and exports artifacts.

Usage:
  python scripts/evaluate_audio_classifier.py \
    --checkpoint ml/checkpoints/audio_classifier/best.pt \
    --manifest data/manifests/audio_manifest.json \
    --split test \
    --device cpu \
    --output reports/audio_evaluation
"""

import os
import sys
import json
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.audio_forensics.audio_evaluator import AudioEvaluator


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 5B — Evaluate Audio Deepfake Classifier")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained audio checkpoint (.pt).")
    parser.add_argument("--manifest", type=str, required=True, help="Path to audio dataset manifest JSON.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"], help="Held-out split to evaluate.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold for SPOOF (1).")
    parser.add_argument("--output", type=str, default="reports/audio_evaluation", help="Output directory.")
    parser.add_argument("--pretty-json", action="store_true", help="Format JSON outputs with indentation.")
    args = parser.parse_args()

    try:
        evaluator = AudioEvaluator(checkpoint_path=args.checkpoint, device=args.device)
        summary = evaluator.evaluate(
            manifest_path=args.manifest,
            split=args.split,
            batch_size=args.batch_size,
            threshold=args.threshold,
            output_dir=args.output,
            pretty_json=args.pretty_json
        )
        m = summary["metrics"]
        print("\nTRUTHNET PHASE 5B — AUDIO EVALUATION SUMMARY\n")
        print(f"Split: {summary['evaluation_split']} | Samples: {m['sample_count']} | Epoch: {summary['checkpoint_epoch']}")
        print(f"Accuracy: {m['accuracy']} | Precision: {m['precision']} | Recall: {m['recall']} | F1: {m['f1_score']}")
        print(f"ROC-AUC: {m['roc_auc']} | PR-AUC: {m['pr_auc']} | EER: {m['eer']} (status={m['eer_status']})")
        print(f"Outputs saved to: {args.output}\n")
    except Exception as e:
        print(f"Evaluation error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
