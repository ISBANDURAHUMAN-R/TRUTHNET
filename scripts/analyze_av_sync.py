"""
TRUTHNET Phase 6 — Audio-Video Synchronization & Cross-Modal Forensics CLI

Usage:
  python scripts/analyze_av_sync.py \
    --input data/videos/sample.mp4 \
    --output reports/av_analysis \
    --device cpu \
    --max-frames 120 \
    --window-duration 2.0 \
    --max-offset 1.0
"""

import os
import sys
import argparse
import logging

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.pipeline import AVForensicAnalyzer


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 6 — Audio-Video Synchronization CLI")
    parser.add_argument("--input", type=str, required=True, help="Path to input video file.")
    parser.add_argument("--audio", type=str, default=None, help="Optional separate audio file (.wav) if FFmpeg is unavailable.")
    parser.add_argument("--output", type=str, default="reports/av_analysis", help="Output directory for report & plots.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--sampling-interval", type=float, default=0.2, help="Video sampling interval in seconds.")
    parser.add_argument("--max-frames", type=int, default=120, help="Maximum sampled video frames.")
    parser.add_argument("--audio-segment-duration", type=float, default=2.0, help="Audio segment duration in seconds.")
    parser.add_argument("--window-duration", type=float, default=2.0, help="Local sync window duration in seconds.")
    parser.add_argument("--max-offset", type=float, default=1.0, help="Max temporal offset search range (+/- seconds).")
    parser.add_argument("--temporal-resolution", type=float, default=25.0, help="Common grid resolution in Hz.")
    parser.add_argument("--face-track-id", type=str, default=None, help="Optional specific face track ID to analyze.")
    parser.add_argument("--audio-checkpoint", type=str, default=None, help="Optional trained Phase 5B audio checkpoint.")
    parser.add_argument("--landmark-backend", type=str, default="auto", choices=["auto", "mediapipe", "none"])
    parser.add_argument("--disable-visualizations", action="store_true", help="Disable visualization output.")
    parser.add_argument("--pretty-json", action="store_true", help="Format output JSON with indentation.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    if not os.path.exists(args.input):
        print(f"Error: Input video not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    if args.audio and not os.path.exists(args.audio):
        print(f"Error: Separate audio file not found: {args.audio}", file=sys.stderr)
        sys.exit(1)

    cfg = AVForensicsConfig(
        sampling_interval_seconds=args.sampling_interval,
        max_frames=args.max_frames,
        audio_segment_duration_seconds=args.audio_segment_duration,
        window_duration_seconds=args.window_duration,
        max_offset_seconds=args.max_offset,
        temporal_resolution_hz=args.temporal_resolution,
        face_track_id=args.face_track_id,
        device=args.device,
        landmark_backend=args.landmark_backend,
        generate_visualizations=not args.disable_visualizations
    )

    try:
        analyzer = AVForensicAnalyzer(
            config=cfg,
            audio_checkpoint_path=args.audio_checkpoint
        )
        report = analyzer.analyze(
            video_path=args.input,
            separate_audio_path=args.audio,
            output_dir=args.output,
            pretty_json=args.pretty_json
        )

        ef = report["evidence_fusion"]
        print("\nTRUTHNET PHASE 6 — AUDIO-VIDEO SYNCHRONIZATION ANALYSIS\n")
        print(f"Video: {report['video_stream_metadata']['filename']} | Status: {report['analysis_status']}")
        print(f"Landmark backend: {report['landmark_backend']} | Audio status: {report['speech_activity']['status']}")
        print(f"Outcome category: {ef['outcome_category']}")
        print(f"Missing modalities: {ef['missing_modalities']}")
        print(f"Report: {report.get('report_path')}\n")

    except Exception as e:
        print(f"Fatal AV synchronization error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
