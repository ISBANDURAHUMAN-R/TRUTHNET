"""
TRUTHNET Phase 4 — Video Forensic Analysis CLI
Executes video ingestion, controlled frame sampling, Phase 2 frame classification,
Phase 3 facial forensics, face tracking, temporal analysis, and report generation.

Usage:
  python scripts/analyze_video.py --input path/to/video.mp4 --checkpoint path/to/best.pt --output reports/video_out
"""

import os
import sys
import argparse

# Ensure repository root is on sys.path when invoked directly as python scripts/analyze_video.py
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.video_forensics.config import VideoForensicsConfig
from ml.video_forensics.pipeline import VideoForensicAnalyzer


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 4 — Video & Temporal Forensics CLI")
    parser.add_argument("--input", type=str, required=True, help="Path to input video (.mp4, .avi, .mov, .mkv).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Phase 2 EfficientNet-B0 checkpoint (.pt).")
    parser.add_argument("--output", type=str, default="reports/video_analysis", help="Output directory for report and charts.")
    parser.add_argument("--sampling-method", type=str, default="uniform", choices=["uniform", "fixed_count", "time_range"], help="Frame sampling strategy.")
    parser.add_argument("--sampling-interval", type=float, default=1.0, help="Interval in seconds for uniform/time_range sampling.")
    parser.add_argument("--fixed-count", type=int, default=16, help="Number of frames for fixed_count sampling.")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum sampled frames cap.")
    parser.add_argument("--start-time", type=float, default=0.0, help="Start timestamp in seconds.")
    parser.add_argument("--end-time", type=float, default=None, help="Optional end timestamp in seconds.")
    parser.add_argument("--face-analysis-interval", type=int, default=3, help="Run Phase 3 facial forensics every N usable frames.")
    parser.add_argument("--disable-gradcam", action="store_true", help="Disable Grad-CAM during Phase 3 frame analysis.")
    parser.add_argument("--disable-visualizations", action="store_true", help="Disable PNG visualization generation.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--pretty-json", action="store_true", help="Format JSON report with indentation.")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input video not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    cfg = VideoForensicsConfig(
        sampling_method=args.sampling_method,
        sampling_interval_seconds=args.sampling_interval,
        fixed_frame_count=args.fixed_count,
        max_frames=args.max_frames,
        start_time_seconds=args.start_time,
        end_time_seconds=args.end_time,
        face_analysis_interval=args.face_analysis_interval,
        enable_gradcam=not args.disable_gradcam,
        generate_visualizations=not args.disable_visualizations,
        device=args.device
    )

    try:
        analyzer = VideoForensicAnalyzer(checkpoint_path=args.checkpoint, config=cfg)
        report = analyzer.analyze(
            video_path=args.input,
            output_dir=args.output,
            pretty_json=args.pretty_json
        )

        ev = report["evidence_summary"]
        print("\nTRUTHNET PHASE 4 — VIDEO FORENSIC ANALYSIS\n")
        print(f"Video: {report['video']['filename']} (SHA-256: {report['video']['sha256'][:16]}...)")
        print(f"Duration: {ev['video_duration_seconds']}s | Sampled: {ev['sampled_frames_count']} | Analyzed: {ev['analyzed_frames_count']}")
        print(f"Face tracks: {ev['face_tracks_count']} | Transitions: {ev['prediction_transition_count']} | Anomalies: {ev['temporal_anomalies_count']}")
        print(f"Report: {report.get('report_path')}")
        print("\nAnalysis completed with documented limitations.\n")

    except Exception as e:
        print(f"Fatal video analysis error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
