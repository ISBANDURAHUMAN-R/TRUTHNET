"""
TRUTHNET Phase 4 — Unified Video Forensic Analyzer
Orchestrates video validation, metadata extraction, controlled frame sampling,
frame quality assessment, Phase 2 classification, Phase 3 facial forensics,
face tracking, temporal analysis, anomaly detection, aggregation, visualization,
and structured JSON reporting.
"""

import os
import time
from dataclasses import asdict
from typing import Dict, Any, List, Optional

from ml.video_forensics.config import VideoForensicsConfig
from ml.video_forensics.video_metadata import VideoMetadataExtractor
from ml.video_forensics.frame_sampler import FrameSampler
from ml.video_forensics.frame_quality import FrameQualityAssessor
from ml.video_forensics.frame_analyzer import FrameAnalyzer
from ml.video_forensics.face_tracking import FaceTracker
from ml.video_forensics.temporal_analysis import TemporalAnalyzer
from ml.video_forensics.anomaly_detection import TemporalAnomalyDetector
from ml.video_forensics.video_aggregator import VideoEvidenceAggregator
from ml.video_forensics.visualization import VideoForensicVisualizer
from ml.video_forensics.report_generator import VideoReportGenerator


class VideoForensicAnalyzer:
    """End-to-end Phase 4 video forensics orchestrator."""

    VERSION = "4.0.0"

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[VideoForensicsConfig] = None
    ):
        self.checkpoint_path = checkpoint_path
        self.config = config or VideoForensicsConfig()

        self.sampler = FrameSampler(config=self.config)
        self.quality_assessor = FrameQualityAssessor(config=self.config)
        self.frame_analyzer = FrameAnalyzer(checkpoint_path=checkpoint_path, config=self.config)
        self.face_tracker = FaceTracker(config=self.config)
        self.temporal_analyzer = TemporalAnalyzer(config=self.config)
        self.anomaly_detector = TemporalAnomalyDetector(config=self.config)
        self.aggregator = VideoEvidenceAggregator()
        self.visualizer = VideoForensicVisualizer()

    def analyze(
        self,
        video_path: str,
        output_dir: Optional[str] = None,
        pretty_json: bool = True
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        warnings: List[str] = []

        # 1. Video validation & metadata
        metadata = VideoMetadataExtractor.extract(video_path)
        warnings.extend(metadata.get("discrepancies", []))

        # 2. Frame sampling
        sampling_out = self.sampler.sample(video_path, metadata)
        sampling_info = sampling_out["sampling_info"]
        raw_frames = sampling_out["frames"]

        # 3. Frame-by-frame quality, Phase 2 inference, and periodic Phase 3 facial forensics
        vis_dir = os.path.join(output_dir, "visualizations") if (output_dir and self.config.generate_visualizations) else None
        processed_records: List[Dict[str, Any]] = []
        thumbnails: List[Dict[str, Any]] = []
        usable_counter = 0

        for item in raw_frames:
            q_res = self.quality_assessor.assess(item)
            is_usable = q_res["status"] in ("usable", "low_quality") and not item.get("duplicate", False)

            run_p3 = False
            if is_usable:
                if usable_counter % max(1, self.config.face_analysis_interval) == 0:
                    run_p3 = True
                usable_counter += 1

            inf_res = self.frame_analyzer.analyze_frame(
                frame_record=item,
                quality_result=q_res,
                run_phase3_forensics=run_p3,
                vis_output_dir=vis_dir
            )

            # Collect lightweight thumbnail for contact sheet before releasing full RGB array
            if item.get("rgb_array") is not None and len(thumbnails) < self.config.contact_sheet_max_frames:
                thumbnails.append({
                    "frame_id": item["frame_id"],
                    "timestamp": item["timestamp_seconds"],
                    "rgb": item["rgb_array"].copy(),
                    "fake_prob": inf_res["probabilities"].get("fake")
                })

            # Immediately release full-resolution frame buffer to conserve RAM
            item.pop("rgb_array", None)

            processed_records.append({
                "frame_id": item["frame_id"],
                "frame_index": item["frame_index"],
                "timestamp_seconds": item["timestamp_seconds"],
                "width": item["width"],
                "height": item["height"],
                "sampling_method": item["sampling_method"],
                "duplicate": item["duplicate"],
                "duplicate_mad": item["duplicate_mad"],
                "decode_ok": item["decode_ok"],
                "quality": q_res,
                **inf_res
            })

        # 4. Face tracking across sampled frames
        face_tracks = self.face_tracker.track(processed_records)

        # 5. Temporal analysis & anomaly detection
        temporal_results = self.temporal_analyzer.analyze(processed_records, face_tracks, metadata)
        anomalies = self.anomaly_detector.detect(temporal_results, face_tracks)

        # 6. Video-level evidence aggregation
        evidence_summary = self.aggregator.aggregate(
            metadata=metadata,
            frame_records=processed_records,
            face_tracks=face_tracks,
            temporal_analysis=temporal_results,
            anomalies=anomalies
        )
        evidence_summary["total_analysis_duration_seconds"] = round(time.perf_counter() - t0, 2)

        # 7. Visualizations
        visualizations: List[Dict[str, str]] = []
        if vis_dir:
            os.makedirs(vis_dir, exist_ok=True)
            p1 = self.visualizer.render_probability_timeline(
                processed_records, anomalies, os.path.join(vis_dir, "01_probability_timeline.png")
            )
            p2 = self.visualizer.render_face_track_continuity(
                face_tracks, metadata.get("duration_seconds") or 1.0, os.path.join(vis_dir, "02_face_track_continuity.png")
            )
            p3 = self.visualizer.render_contact_sheet(
                thumbnails, os.path.join(vis_dir, "03_frame_contact_sheet.png")
            )
            visualizations = [
                {"type": "probability_timeline", "path": p1},
                {"type": "face_track_continuity", "path": p2},
                {"type": "frame_contact_sheet", "path": p3}
            ]

        models_info = [
            {
                "role": "frame_level_image_classifier",
                "model_name": "EfficientNet-B0",
                "checkpoint_filename": os.path.basename(self.checkpoint_path),
                "note": "Image classifier applied to sampled frames; not a trained temporal video model."
            }
        ]

        status = "completed" if evidence_summary["failed_frames_count"] == 0 else "partial"

        report = VideoReportGenerator.build_report(
            video_metadata=metadata,
            sampling_info=sampling_info,
            models_info=models_info,
            frames=processed_records,
            face_tracks=face_tracks,
            temporal_analysis=temporal_results,
            anomalies=anomalies,
            evidence_summary=evidence_summary,
            visualizations=visualizations,
            warnings=warnings,
            config_dict=asdict(self.config),
            analysis_status=status
        )

        if output_dir:
            report_path = os.path.join(output_dir, "report.json")
            VideoReportGenerator.save_json(report, report_path, pretty=pretty_json)
            report["report_path"] = report_path

        return report
