"""
TRUTHNET Phase 6 — Unified Audio-Video Synchronization & Cross-Modal Analyzer
Orchestrates video/audio ingestion, master timeline, speech activity, face tracking,
mouth landmark detection, mouth motion, global & local synchronization, optional
Phase 5 audio inference, cross-modal evidence fusion, visualizations, and reporting.
"""

import os
import time
from dataclasses import asdict
from typing import Dict, Any, List, Optional

from ml.facial_forensics.face_detector import create_face_detector
from ml.video_forensics.face_tracking import FaceTracker
from ml.video_forensics.config import VideoForensicsConfig
from ml.audio_forensics.audio_segmenter import AudioSegmenter
from ml.audio_forensics.feature_extractor import AcousticFeatureExtractor
from ml.audio_forensics.inference_engine import AudioInferenceEngine
from ml.audio_forensics.config import AudioForensicsConfig

from ml.av_forensics.config import AVForensicsConfig
from ml.av_forensics.av_video_loader import AVVideoLoader
from ml.av_forensics.av_audio_extractor import AVAudioExtractor
from ml.av_forensics.timeline import MasterTimeline
from ml.av_forensics.speech_activity import SpeechActivityDetector
from ml.av_forensics.mouth_landmarks import BaseMouthLandmarkBackend, create_mouth_landmark_backend
from ml.av_forensics.mouth_motion import MouthMotionAnalyzer
from ml.av_forensics.audio_video_alignment import AudioVideoAligner
from ml.av_forensics.synchronization_analyzer import SynchronizationAnalyzer
from ml.av_forensics.cross_modal_analyzer import CrossModalAnalyzer
from ml.av_forensics.evidence_fusion import EvidenceFusionEngine
from ml.av_forensics.visualization import AVForensicVisualizer
from ml.av_forensics.report_generator import AVReportGenerator


class AVForensicAnalyzer:
    """End-to-end Phase 6 cross-modal synchronization and forensic intelligence engine."""

    VERSION = "6.0.0"

    def __init__(
        self,
        config: Optional[AVForensicsConfig] = None,
        audio_checkpoint_path: Optional[str] = None,
        mouth_landmark_backend: Optional[BaseMouthLandmarkBackend] = None
    ):
        self.config = config or AVForensicsConfig()
        self.audio_checkpoint_path = audio_checkpoint_path

        self.audio_extractor = AVAudioExtractor(target_sample_rate=self.config.target_sample_rate)
        self.timeline = MasterTimeline(
            video_start_offset=self.config.video_start_offset_seconds,
            audio_start_offset=self.config.audio_start_offset_seconds,
            resolution_hz=self.config.temporal_resolution_hz
        )
        self.speech_detector = SpeechActivityDetector(config=self.config)
        self.face_detector = create_face_detector(prefer_mediapipe=True)
        self.face_tracker = FaceTracker(VideoForensicsConfig())
        self.landmark_backend = mouth_landmark_backend or create_mouth_landmark_backend(self.config.landmark_backend)
        self.mouth_motion_analyzer = MouthMotionAnalyzer()
        self.global_aligner = AudioVideoAligner(config=self.config)
        self.local_sync_analyzer = SynchronizationAnalyzer(config=self.config)
        self.cross_modal_analyzer = CrossModalAnalyzer()
        self.fusion_engine = EvidenceFusionEngine(config=self.config)
        self.visualizer = AVForensicVisualizer()

        self.audio_inference_engine = (
            AudioInferenceEngine(checkpoint_path=audio_checkpoint_path, device=self.config.device)
            if audio_checkpoint_path else None
        )

    def analyze(
        self,
        video_path: str,
        separate_audio_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        pretty_json: bool = True
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        warnings: List[str] = []

        # 1. Video ingestion & presentation timestamps
        vid_out = AVVideoLoader.inspect_and_sample(
            video_path=video_path,
            sampling_interval_seconds=self.config.sampling_interval_seconds,
            max_frames=self.config.max_frames
        )
        video_meta = vid_out["metadata"]
        raw_frames = vid_out["frames"]
        img_w = video_meta.get("width") or 224
        img_h = video_meta.get("height") or 224

        # 2. Audio extraction or separate audio loading
        audio_out = self.audio_extractor.extract_or_load(
            video_path=video_path,
            separate_audio_path=separate_audio_path
        )
        if audio_out["status"] != "available":
            warnings.append(audio_out.get("reason") or "Audio stream unavailable.")

        sig_1d = audio_out.get("signal_1d")
        audio_sr = audio_out.get("sample_rate")

        # 3. Master timeline summary
        timeline_info = self.timeline.build_timeline_summary(
            video_frames=raw_frames,
            audio_sample_count=len(sig_1d) if sig_1d is not None else None,
            audio_sample_rate=audio_sr
        )

        # 4. Speech activity estimation
        speech_activity = self.speech_detector.analyze(
            signal_1d=sig_1d,
            sample_rate=audio_sr,
            audio_start_offset=self.config.audio_start_offset_seconds
        )

        # 5. Optional Phase 5B trained audio classifier integration
        audio_model_available = bool(self.audio_inference_engine and self.audio_inference_engine.model_available)
        audio_model_summary: Optional[Dict[str, Any]] = None
        if self.audio_checkpoint_path:
            if not audio_model_available:
                warnings.append(
                    self.audio_inference_engine.unavailable_reason
                    if self.audio_inference_engine else "Audio model unavailable."
                )
            elif sig_1d is not None and audio_sr is not None:
                acfg = AudioForensicsConfig(
                    target_sample_rate=audio_sr,
                    segment_duration_seconds=self.config.audio_segment_duration_seconds
                )
                segs = AudioSegmenter(acfg).segment(sig_1d, audio_sr)
                f_ext = AcousticFeatureExtractor(acfg)
                spoof_scores = []
                for s in segs:
                    feats = f_ext.extract(s["audio"], audio_sr)
                    if feats.get("status") == "success":
                        p = self.audio_inference_engine.predict_segment(feats["matrices"]["log_mel"])
                        if p.get("inference_status") == "success":
                            spoof_scores.append(p["probabilities"]["spoof"])
                audio_model_summary = {
                    "model_predictions_available": bool(spoof_scores),
                    "segments_scored": len(spoof_scores),
                    "mean_spoof_score": round(sum(spoof_scores) / len(spoof_scores), 4) if spoof_scores else None
                }
        else:
            audio_model_summary = {"model_predictions_available": False, "note": "audio_model_unavailable"}

        # 6. Face detection, tracking, and mouth landmark detection (releasing RGB buffers per frame)
        track_input_records: List[Dict[str, Any]] = []
        frame_rgb_map: Dict[int, Any] = {}

        for idx, f in enumerate(raw_frames):
            fid = f"frame_{idx + 1:06d}"
            ts = round(float(f["pts_seconds"]) + self.config.video_start_offset_seconds, 4)
            rgb = f.pop("rgb_array", None)
            faces = []
            if f.get("decode_ok") and rgb is not None:
                det = self.face_detector.detect(rgb)
                faces = det.get("faces", [])
                if self.landmark_backend.is_available:
                    frame_rgb_map[f["frame_index"]] = rgb

            track_input_records.append({
                "frame_id": fid,
                "frame_index": f["frame_index"],
                "timestamp_seconds": ts,
                "width": img_w,
                "height": img_h,
                "faces": faces
            })

        face_tracks = self.face_tracker.track(track_input_records)
        if self.config.face_track_id:
            face_tracks = [t for t in face_tracks if t["track_id"] == self.config.face_track_id]

        # 7. Per-track mouth landmarks, mouth motion, global & local sync
        frame_idx_lookup = {r["frame_id"]: r["frame_index"] for r in track_input_records}
        track_analyses: List[Dict[str, Any]] = []
        any_landmarks_ok = False

        for tr in face_tracks:
            tid = tr["track_id"]
            lm_records: List[Dict[str, Any]] = []
            for obs in tr.get("observations", []):
                f_idx = frame_idx_lookup[obs["frame_id"]]
                rgb_ref = frame_rgb_map.get(f_idx)
                lm_res = self.landmark_backend.detect_mouth_landmarks(
                    rgb_frame=rgb_ref,
                    face_bbox=obs["bbox"],
                    frame_index=f_idx,
                    timestamp_seconds=obs["timestamp_seconds"],
                    track_id=tid
                )
                if lm_res.get("status") == "success":
                    any_landmarks_ok = True
                lm_records.append(lm_res)

            mm_res = self.mouth_motion_analyzer.analyze_track(tid, lm_records)

            if speech_activity["status"] == "success" and mm_res["status"] == "success":
                ga_res = self.global_aligner.align(
                    speech_activity["timestamps"],
                    speech_activity["activity_values"],
                    mm_res["timestamps"],
                    mm_res["normalized_opening_ratio"]
                )
                la_res = self.local_sync_analyzer.analyze_local_windows(
                    speech_activity["timestamps"],
                    speech_activity["activity_values"],
                    mm_res["timestamps"],
                    mm_res["normalized_opening_ratio"],
                    track_id=tid
                )
            else:
                ga_res = {"status": "unavailable", "offset_seconds": None, "peak_correlation": None, "reliability": "unavailable"}
                la_res = {"track_id": tid, "status": "insufficient_evidence", "windows": [], "offset_shift_events": []}

            track_analyses.append({
                "track_id": tid,
                "first_timestamp": tr["first_timestamp"],
                "last_timestamp": tr["last_timestamp"],
                "observation_count": tr["observation_count"],
                "identity_verified": False,
                "mouth_motion": mm_res,
                "global_alignment": ga_res,
                "local_alignment": la_res
            })

        frame_rgb_map.clear()

        landmark_status = "available" if any_landmarks_ok else "mouth_landmarks_unavailable"
        if not self.landmark_backend.is_available:
            warnings.append("Mouth landmark backend unavailable; mouth motion and AV synchronization skipped.")

        # 8. Cross-modal evidence & fusion
        cross_modal_ev = self.cross_modal_analyzer.build_evidence(
            speech_activity=speech_activity,
            track_analyses=track_analyses,
            audio_model_summary=audio_model_summary
        )
        fusion_res = self.fusion_engine.fuse(
            audio_status=audio_out["status"],
            landmark_status=landmark_status,
            track_analyses=track_analyses,
            audio_model_available=audio_model_available,
            audio_model_summary=audio_model_summary
        )

        # 9. Visualizations (rendered only when real signals exist)
        visualizations: List[Dict[str, str]] = []
        if output_dir and self.config.generate_visualizations:
            vis_dir = os.path.join(output_dir, "visualizations")
            for tr in track_analyses:
                tid = tr["track_id"]
                mm = tr["mouth_motion"]
                ga = tr["global_alignment"]
                if speech_activity["status"] == "success" and mm["status"] == "success":
                    p1 = self.visualizer.render_speech_vs_mouth(
                        speech_activity["timestamps"], speech_activity["activity_values"],
                        mm["timestamps"], mm["normalized_opening_ratio"],
                        tid, os.path.join(vis_dir, f"{tid}_speech_vs_mouth.png")
                    )
                    if p1:
                        visualizations.append({"type": "speech_vs_mouth", "track_id": tid, "path": p1})
                if ga.get("status") == "success" and ga.get("lag_curve"):
                    p2 = self.visualizer.render_cross_correlation_curve(
                        ga["lag_curve"], ga.get("offset_seconds"),
                        tid, os.path.join(vis_dir, f"{tid}_cross_correlation.png")
                    )
                    if p2:
                        visualizations.append({"type": "cross_correlation", "track_id": tid, "path": p2})

        analysis_status = (
            "completed"
            if (audio_out["status"] == "available" and landmark_status == "available")
            else "partial"
        )

        report = AVReportGenerator.build_report(
            video_metadata=video_meta,
            audio_metadata={
                "audio_source": audio_out.get("audio_source"),
                "is_embedded_stream": audio_out.get("is_embedded_stream"),
                **(audio_out.get("metadata") or {})
            },
            config_dict=asdict(self.config),
            landmark_backend=self.landmark_backend.backend_name,
            model_metadata={
                "audio_model_status": "loaded" if audio_model_available else "audio_model_unavailable",
                "checkpoint_sha256": self.audio_inference_engine.checkpoint_sha256 if self.audio_inference_engine else None
            },
            timeline_info=timeline_info,
            speech_activity=speech_activity,
            track_analyses=track_analyses,
            cross_modal_evidence=cross_modal_ev,
            fusion_result=fusion_res,
            visualizations=visualizations,
            warnings=warnings,
            processing_duration_seconds=time.perf_counter() - t0,
            analysis_status=analysis_status
        )

        if output_dir:
            report_path = os.path.join(output_dir, "report.json")
            AVReportGenerator.save_json(report, report_path, pretty=pretty_json)
            report["report_path"] = report_path

        return report
