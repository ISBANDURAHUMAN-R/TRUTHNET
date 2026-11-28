"""
TRUTHNET Phase 5 — Audio Forensic Analysis CLI
Executes audio validation, preprocessing, segmentation, acoustic feature extraction,
spectral/temporal artifact analysis, optional model inference, and JSON reporting.

Usage:
  python scripts/analyze_audio.py --input data/audio/sample.wav --output reports/audio_analysis --device cpu
"""

import os
import sys
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.pipeline import AudioForensicAnalyzer


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 5 — Audio & Acoustic Forensics CLI")
    parser.add_argument("--input", type=str, required=True, help="Path to input audio file (.wav, etc.).")
    parser.add_argument("--output", type=str, default="reports/audio_analysis", help="Output directory for report & charts.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained audio model checkpoint (.pt).")
    parser.add_argument("--segment-duration", type=float, default=3.0, help="Segment duration in seconds.")
    parser.add_argument("--segment-overlap", type=float, default=0.5, help="Overlap duration for overlap mode.")
    parser.add_argument("--segmentation-mode", type=str, default="fixed", choices=["fixed", "overlap", "energy_vad", "time_range"])
    parser.add_argument("--start-time", type=float, default=0.0, help="Start timestamp in seconds.")
    parser.add_argument("--end-time", type=float, default=None, help="End timestamp in seconds.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Target resampling rate in Hz.")
    parser.add_argument("--max-segments", type=int, default=120, help="Maximum segment count cap.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--disable-visualizations", action="store_true", help="Disable PNG visualization generation.")
    parser.add_argument("--disable-inference", action="store_true", help="Disable neural classifier inference.")
    parser.add_argument("--pretty-json", action="store_true", help="Format JSON report with indentation.")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input audio not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    cfg = AudioForensicsConfig(
        target_sample_rate=args.sample_rate,
        segmentation_mode=args.segmentation_mode,
        segment_duration_seconds=args.segment_duration,
        segment_overlap_seconds=args.segment_overlap,
        start_time_seconds=args.start_time,
        end_time_seconds=args.end_time,
        max_segments=args.max_segments,
        device=args.device,
        generate_visualizations=not args.disable_visualizations
    )

    try:
        analyzer = AudioForensicAnalyzer(
            checkpoint_path=args.checkpoint,
            config=cfg,
            enable_inference=not args.disable_inference
        )
        report = analyzer.analyze(
            audio_path=args.input,
            output_dir=args.output,
            pretty_json=args.pretty_json
        )

        ev = report["evidence_summary"]
        print("\nTRUTHNET PHASE 5 — AUDIO FORENSIC ANALYSIS\n")
        print(f"Audio: {report['audio']['filename']} (SHA-256: {report['audio']['sha256'][:16]}...)")
        print(f"Duration: {ev['duration_seconds']}s | Segments: {ev['total_segments']} | Analyzed: {ev['analyzed_segments']}")
        print(f"Quality: {ev['overall_signal_quality']} | Spectral observations: {ev['spectral_observations_count']}")
        print(f"Trained model available: {ev['model_prediction_summary']['model_predictions_available']}")
        print(f"Report: {report.get('report_path')}")
        print("\nAnalysis completed with documented limitations.\n")

    except Exception as e:
        print(f"Fatal audio analysis error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
