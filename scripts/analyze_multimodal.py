"""
TRUTHNET Phase 7F — Multimodal Forensic Analysis CLI
Runs unified multimodal forensic analysis over supported input combinations
(image, video, audio) with optional trained multimodal checkpoint.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ml.multimodal_intelligence.pipeline import MultimodalIntelligencePipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze media with TRUTHNET Phase 7 Multimodal Intelligence.")
    parser.add_argument("--image", type=str, default=None, help="Path to image file.")
    parser.add_argument("--video", type=str, default=None, help="Path to video file.")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained multimodal checkpoint (.pt).")
    parser.add_argument("--output", type=str, default=None, help="Output directory for JSON report and charts.")
    parser.add_argument("--device", type=str, default="cpu", help="Execution device (cpu, cuda, auto).")
    parser.add_argument("--pretty-json", action="store_true", help="Pretty-print JSON output to stdout.")
    args = parser.parse_args()

    if not any([args.image, args.video, args.audio]):
        parser.error("At least one of --image, --video, or --audio must be provided.")

    for flag, path in (("--image", args.image), ("--video", args.video), ("--audio", args.audio)):
        if path is not None and not os.path.exists(path):
            parser.error(f"Input file for {flag} does not exist: {path}")

    pipeline = MultimodalIntelligencePipeline(checkpoint_path=args.checkpoint, device=args.device)
    report = pipeline.analyze(
        image_path=args.image,
        video_path=args.video,
        audio_path=args.audio,
        output_dir=args.output,
    )
    print(json.dumps(report, indent=2 if args.pretty_json else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
