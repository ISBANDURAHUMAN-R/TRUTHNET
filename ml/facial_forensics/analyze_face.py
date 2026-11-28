"""
TRUTHNET Phase 3 — Facial Forensics & Explainability CLI
Executes landmark analysis, exploratory artifact checks, and Grad-CAM attribution
on a target image using a Phase 2 checkpoint.

Usage:
  python -m ml.facial_forensics.analyze_face --checkpoint path/to/best.pt --image path/to/face.jpg --output-dir reports/xai
"""

import sys
import argparse
import json

from ml.facial_forensics.pipeline import FacialForensicsPipeline


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 3 Facial Forensics & Grad-CAM CLI")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Phase 2 checkpoint (.pt).")
    parser.add_argument("--image", type=str, required=True, help="Path to target image.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save Grad-CAM & landmark PNGs.")
    parser.add_argument("--target-class", type=int, default=1, choices=[0, 1], help="Class to explain (0=REAL, 1=FAKE).")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', 'cuda').")
    args = parser.parse_args()

    try:
        pipeline = FacialForensicsPipeline(checkpoint_path=args.checkpoint, device=args.device)
        report = pipeline.analyze(
            image_path=args.image,
            output_dir=args.output_dir,
            target_class=args.target_class
        )
        print("\n" + "=" * 60)
        print("TRUTHNET PHASE 3 — FACIAL FORENSICS & XAI REPORT")
        print("=" * 60)
        print(json.dumps(report, indent=2))
        print("=" * 60 + "\n")
    except Exception as e:
        print(f"Facial forensics analysis failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
