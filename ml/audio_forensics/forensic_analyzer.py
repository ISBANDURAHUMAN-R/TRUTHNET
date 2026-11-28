"""
TRUTHNET Phase 5 — Unified Audio Forensic Analyzer
"""

import os
import time
from dataclasses import asdict
from typing import Dict, Any, List, Optional

from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.audio_loader import AudioLoader
from ml.audio_forensics.audio_metadata import AudioMetadataExtractor
from ml.audio_forensics.audio_preprocessor import AudioForensicPreprocessor
from ml.audio_forensics.audio_segmenter import AudioSegmenter
from ml.audio_forensics.audio_quality import AudioQualityAssessor
from ml.audio_forensics.feature_extractor import AcousticFeatureExtractor
from ml.audio_forensics.artifact_analyzer import AudioArtifactAnalyzer
from ml.audio_forensics.inference_engine import AudioInferenceEngine
from ml.audio_forensics.evidence_aggregator import AudioEvidenceAggregator
from ml.audio_forensics.visualization import AudioForensicVisualizer
from ml.audio_forensics.report_generator import AudioReportGenerator


class AudioForensicAnalyzer:
    """End-to-end Phase 5 acoustic and audio deepfake forensics orchestrator."""

    VERSION = "5.0.0"

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config: Optional[AudioForensicsConfig] = None,
        enable_inference: bool = True
    ):
        self.config = config or AudioForensicsConfig()
        self.checkpoint_path = checkpoint_path
        self.enable_inference = enable_inference

        self.preprocessor = AudioForensicPreprocessor(config=self.config)
        self.segmenter = AudioSegmenter(config=self.config)
        self.quality_assessor = AudioQualityAssessor(config=self.config)
        self.feature_extractor = AcousticFeatureExtractor(config=self.config)
        self.artifact_analyzer = AudioArtifactAnalyzer(config=self.config)
        self.inference_engine = (
            AudioInferenceEngine(checkpoint_path=checkpoint_path, device=self.config.device)
            if enable_inference else None
        )
        self.aggregator = AudioEvidenceAggregator()
        self.visualizer = AudioForensicVisualizer()

    def analyze(
        self,
        audio_path: str,
        output_dir: Optional[str] = None,
        pretty_json: bool = True
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        warnings: List[str] = []

        # 1. Decode & metadata
        raw_2d, decode_info = AudioLoader.load(audio_path)
        metadata = AudioMetadataExtractor.extract(audio_path, decode_info)

        # 2. Preprocess (preserving original metadata)
        sig_1d, prep_info = self.preprocessor.process(raw_2d, metadata["sample_rate"])

        # 3. Overall signal quality
        quality_overall = self.quality_assessor.assess(sig_1d, raw_audio_2d=raw_2d)
        if quality_overall.get("reasons"):
            warnings.extend(quality_overall["reasons"])
        del raw_2d  # Release multi-channel raw buffer

        # 4. Segmentation
        raw_segments = self.segmenter.segment(sig_1d, self.config.target_sample_rate)

        # 5. Per-segment quality, acoustic features, and honest inference
        segment_records: List[Dict[str, Any]] = []
        for seg in raw_segments:
            seg_audio = seg.pop("audio")
            if seg["status"] == "skipped_silence":
                segment_records.append({
                    **seg,
                    "quality": {"status": "skipped_silence"},
                    "features_summary": None,
                    "prediction": None
                })
                continue

            seg_q = self.quality_assessor.assess(seg_audio)
            feats = self.feature_extractor.extract(seg_audio, self.config.target_sample_rate)

            pred = None
            if self.inference_engine is not None and feats.get("status") == "success":
                pred = self.inference_engine.predict_segment(feats["matrices"]["log_mel"])

            features_summary = None
            if feats.get("status") == "success":
                features_summary = {
                    "time_domain": feats["time_domain"],
                    "frequency_domain": feats["frequency_domain"],
                    "speech_features": feats["speech_features"]
                }

            segment_records.append({
                **seg,
                "quality": seg_q,
                "features_summary": features_summary,
                "prediction": pred
            })

        # 6. Overall acoustic features & visualizations
        full_feats = self.feature_extractor.extract(sig_1d, self.config.target_sample_rate)
        overall_feat_summary = (
            {
                "time_domain": full_feats["time_domain"],
                "frequency_domain": full_feats["frequency_domain"],
                "speech_features": full_feats["speech_features"]
            }
            if full_feats.get("status") == "success" else {"status": "unavailable"}
        )

        # 7. Spectral & temporal artifact analysis
        artifact_results = self.artifact_analyzer.analyze(segment_records)

        # 8. Model availability metadata
        model_available = bool(self.inference_engine and self.inference_engine.model_available)
        if self.inference_engine and not model_available and self.inference_engine.unavailable_reason:
            warnings.append(self.inference_engine.unavailable_reason)

        models_info = [
            {
                "model_name": "logmel_cnn",
                "available": model_available,
                "checkpoint_sha256": self.inference_engine.checkpoint_sha256 if self.inference_engine else None,
                "status": "loaded" if model_available else "unavailable_untrained_model"
            }
        ]

        # 9. Evidence aggregation
        evidence_summary = self.aggregator.aggregate(
            metadata=metadata,
            quality_overall=quality_overall,
            segment_records=segment_records,
            artifact_results=artifact_results,
            model_available=model_available
        )
        evidence_summary["total_analysis_duration_seconds"] = round(time.perf_counter() - t0, 3)

        # 10. Visualizations
        visualizations: List[Dict[str, str]] = []
        if output_dir and self.config.generate_visualizations:
            vis_dir = os.path.join(output_dir, "visualizations")
            prefix = os.path.splitext(metadata["filename"])[0]
            matrices = full_feats.get("matrices", {}) if full_feats.get("status") == "success" else {}
            visualizations = self.visualizer.generate_all(
                output_dir=vis_dir,
                prefix=prefix,
                signal_1d=sig_1d,
                sample_rate=self.config.target_sample_rate,
                log_mel=matrices.get("log_mel"),
                mfcc=matrices.get("mfcc")
            )

        report = AudioReportGenerator.build_report(
            audio_metadata=metadata,
            preprocessing_info=prep_info,
            quality_overall=quality_overall,
            models_info=models_info,
            segments=segment_records,
            acoustic_features_overall=overall_feat_summary,
            artifact_results=artifact_results,
            evidence_summary=evidence_summary,
            visualizations=visualizations,
            warnings=warnings,
            config_dict=asdict(self.config),
            analysis_status="completed"
        )

        if output_dir:
            report_path = os.path.join(output_dir, "report.json")
            AudioReportGenerator.save_json(report, report_path, pretty=pretty_json)
            report["report_path"] = report_path

        return report
