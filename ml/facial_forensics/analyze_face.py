"""
TRUTHNET Phase 3 — Facial Forensic Analysis CLI
Executes Phase 2 classification, facial geometry, exploratory artifact indicators,
Grad-CAM explainability, visualization generation, and structured JSON reporting.

Usage:
  python -m ml.facial_forensics.analyze_face --checkpoint PATH --image PATH --output-dir DIR
"""

import os
import sys
import argparse

from ml.facial_forensics.pipeline import FacialForensicAnalyzer


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 3 — Facial Forensic Analysis CLI")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Phase 2 checkpoint (.pt).")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    parser.add_argument("--output-dir", type=str, default="reports/phase3_output", help="Directory for report & visualizations.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--target-class", type=str, default="predicted", choices=["predicted", "real", "fake"], help="Grad-CAM target class.")
    parser.add_argument("--disable-gradcam", action="store_true", help="Disable Grad-CAM computation.")
    parser.add_argument("--disable-artifacts", action="store_true", help="Disable boundary/FFT/texture artifact analysis.")
    parser.add_argument("--disable-visualizations", action="store_true", help="Disable PNG visualization generation.")
    parser.add_argument("--pretty-json", action="store_true", help="Format output JSON with indentation.")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.image):
        print(f"Error: Input image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    try:
        analyzer = FacialForensicAnalyzer(checkpoint_path=args.checkpoint, device=args.device)
        report = analyzer.analyze(
            image_path=args.image,
            output_dir=args.output_dir,
            target_class=args.target_class,
            enable_gradcam=not args.disable_gradcam,
            enable_artifacts=not args.disable_artifacts,
            generate_visualizations=not args.disable_visualizations,
            pretty_json=args.pretty_json
        )

        clf = report["classifier_output"]
        art = report["artifact_metrics"]
        print("\nTRUTHNET PHASE 3 — FACIAL FORENSIC ANALYSIS\n")
        print(f"Image: {report['input']['filename']}")
        print(f"SHA-256: {report['input']['image_sha256']}")
        print(f"Faces detected: {report['faces_detected']}")
        print(f"Classifier result: {clf['predicted_class']} (real={clf['probabilities'].get('real')}, fake={clf['probabilities'].get('fake')})")
        print(f"Grad-CAM: {report['grad_cam_summary']['status']}")
        print(f"Boundary analysis: {art.get('boundary_analysis', {}).get('status')}")
        print(f"Frequency analysis: {art.get('frequency_analysis', {}).get('status')}")
        print(f"Texture analysis: {art.get('texture_analysis', {}).get('status')}\n")
        print(f"Report: {report.get('report_path')}")
        if not args.disable_visualizations:
            print(f"Visualizations: {os.path.join(args.output_dir, 'visualizations')}/")
        print("\nAnalysis completed with documented limitations.\n")

    except Exception as e:
        print(f"Fatal analysis error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
