"""
TRUTHNET Phase 7F — Unified Multimodal Intelligence Pipeline
Orchestrates earlier-phase analyzers (or precomputed reports), EvidenceAdapter,
MultimodalInferenceEngine, ReliabilityEstimator, ExplainabilityEngine, DecisionEngine,
and MultimodalReportGenerator.
"""

import hashlib
import os
from typing import Dict, Any, Optional, List

from ml.multimodal_intelligence.config import MultimodalConfig
from ml.multimodal_intelligence.modality_registry import ModalityRegistry
from ml.multimodal_intelligence.evidence_adapter import EvidenceAdapter
from ml.multimodal_intelligence.reliability_estimator import ReliabilityEstimator
from ml.multimodal_intelligence.decision_engine import MultimodalDecisionEngine
from ml.multimodal_intelligence.inference_engine import MultimodalInferenceEngine
from ml.multimodal_intelligence.explainability import MultimodalExplainabilityEngine
from ml.multimodal_intelligence.report_generator import MultimodalReportGenerator


def _sha256_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class MultimodalIntelligencePipeline:
    """End-to-end Phase 7 inference and forensic reporting pipeline."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config: Optional[MultimodalConfig] = None,
        device: str = "cpu",
        image_checkpoint_path: Optional[str] = None,
        audio_checkpoint_path: Optional[str] = None,
    ):
        self.config = config or MultimodalConfig(device=device)
        self.image_checkpoint_path = image_checkpoint_path
        self.audio_checkpoint_path = audio_checkpoint_path
        self.inference_engine = MultimodalInferenceEngine(checkpoint_path=checkpoint_path, device=device)
        self.decision_engine = MultimodalDecisionEngine(
            authentic_threshold=self.config.authentic_threshold,
            manipulated_threshold=self.config.manipulated_threshold,
            max_inconclusive_entropy=self.config.max_inconclusive_entropy,
        )

    def analyze(
        self,
        image_path: Optional[str] = None,
        video_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        phase3_report: Optional[Dict[str, Any]] = None,
        phase4_report: Optional[Dict[str, Any]] = None,
        phase5_report: Optional[Dict[str, Any]] = None,
        phase6_report: Optional[Dict[str, Any]] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        warnings: List[str] = []
        errors: List[str] = []

        # Run earlier-phase pipelines when raw media paths are supplied without precomputed reports
        if image_path and phase3_report is None:
            try:
                if self.image_checkpoint_path and os.path.exists(self.image_checkpoint_path):
                    from ml.facial_forensics.pipeline import FacialForensicsPipeline
                    phase3_report = FacialForensicsPipeline(
                        checkpoint_path=self.image_checkpoint_path, device=self.config.device
                    ).analyze(image_path=image_path, output_dir=output_dir)
                else:
                    # Run Phase 3 face/artifact/quality analysis without a Phase 2 classifier checkpoint
                    import cv2
                    from ml.facial_forensics.face_detector import HaarFaceDetector
                    from ml.facial_forensics.face_quality import FaceQualityAssessor
                    from ml.facial_forensics.artifact_analyzer import FacialArtifactAnalyzer
                    img_bgr = cv2.imread(image_path)
                    if img_bgr is None:
                        raise ValueError(f"Could not read image: {image_path}")
                    rgb_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    det = HaarFaceDetector().detect(rgb_img)
                    faces_list = det.get("faces", []) if isinstance(det, dict) else []
                    face_bbox = faces_list[0] if faces_list else None
                    q_res = FaceQualityAssessor().assess(rgb_img, face_bbox)
                    if face_bbox and all(k in face_bbox for k in ("x", "y", "w", "h")):
                        x, y, w, h = int(face_bbox["x"]), int(face_bbox["y"]), int(face_bbox["w"]), int(face_bbox["h"])
                        crop_rgb = rgb_img[max(0, y):y + h, max(0, x):x + w]
                    else:
                        crop_rgb = rgb_img
                    art_raw = FacialArtifactAnalyzer().analyze(crop_rgb)
                    art_res = {
                        "boundary": art_raw.get("boundary_analysis", {}),
                        "frequency": art_raw.get("frequency_analysis", {}),
                        "texture": art_raw.get("texture_analysis", {}),
                    }
                    phase3_report = {
                        "analysis_status": "completed",
                        "faces_detected": len(faces_list),
                        "input": {"image_sha256": _sha256_file(image_path)},
                        "classifier_output": {"inference_status": "unavailable_untrained_model", "probabilities": None},
                        "artifact_metrics": art_res,
                        "quality_assessment": q_res,
                    }
                    warnings.append("image: No Phase 2 image checkpoint provided; ran Phase 3 artifact/quality analysis only.")
            except Exception as e:
                errors.append(f"image_pipeline_error: {e}")

        if video_path and phase4_report is None:
            try:
                if self.image_checkpoint_path and os.path.exists(self.image_checkpoint_path):
                    from ml.video_forensics.pipeline import VideoForensicsPipeline
                    phase4_report = VideoForensicsPipeline(
                        checkpoint_path=self.image_checkpoint_path
                    ).analyze(video_path=video_path, output_dir=output_dir)
                else:
                    warnings.append("video: No Phase 2 image checkpoint provided for Phase 4 frame analysis.")
            except Exception as e:
                errors.append(f"video_pipeline_error: {e}")

        if audio_path and phase5_report is None:
            try:
                from ml.audio_forensics.pipeline import AudioForensicsPipeline
                phase5_report = AudioForensicsPipeline(
                    checkpoint_path=self.audio_checkpoint_path
                ).analyze(audio_path=audio_path, output_dir=output_dir)
            except Exception as e:
                errors.append(f"audio_pipeline_error: {e}")

        if video_path and audio_path and phase6_report is None:
            try:
                from ml.av_forensics.pipeline import AVForensicsPipeline
                phase6_report = AVForensicsPipeline(
                    audio_checkpoint_path=self.audio_checkpoint_path
                ).analyze(video_path=video_path, separate_audio_path=audio_path, output_dir=output_dir)
            except Exception as e:
                errors.append(f"av_sync_pipeline_error: {e}")

        bundle = EvidenceAdapter.build_bundle(
            phase3_report=phase3_report,
            phase4_report=phase4_report,
            phase5_report=phase5_report,
            phase6_report=phase6_report,
        )
        warnings.extend(bundle.warnings)

        availability = bundle.availability_summary()
        input_mode = ModalityRegistry.describe_input_mode(availability)
        has_any = ModalityRegistry.has_any_usable_modality(availability)

        reliability = ReliabilityEstimator.estimate_bundle(bundle)
        fusion_out = self.inference_engine.predict_bundle(bundle, max_video_frames=self.config.max_video_frames)
        batch_for_xai = fusion_out.pop("batch", None)

        attribution: Dict[str, Any] = {"status": "unavailable", "reason": "No trained fusion inference executed."}
        if fusion_out.get("inference_status") == "success" and batch_for_xai is not None and self.inference_engine.model is not None:
            attribution = MultimodalExplainabilityEngine.explain(
                model=self.inference_engine.model,
                features=batch_for_xai["features"],
                modality_mask=batch_for_xai["modality_mask"],
                temporal_seq=batch_for_xai["temporal"]["sequence"],
                temporal_timestamps=batch_for_xai["temporal"]["timestamps"],
                temporal_mask=batch_for_xai["temporal"]["valid_mask"],
                output_dir=output_dir,
            )

        unc = fusion_out.get("uncertainty") or {}
        decision = self.decision_engine.decide(
            probabilities=fusion_out.get("probabilities"),
            normalized_entropy=unc.get("normalized_entropy"),
            has_available_modality=has_any,
            model_trained=(fusion_out.get("inference_status") == "success"),
            overall_reliability=reliability.get("overall_reliability"),
        )

        report = MultimodalReportGenerator.build_report(
            input_hashes={
                "image_sha256": _sha256_file(image_path),
                "video_sha256": _sha256_file(video_path),
                "audio_sha256": _sha256_file(audio_path),
            },
            input_metadata={
                "input_mode": input_mode,
                "image_path": image_path,
                "video_path": video_path,
                "audio_path": audio_path,
            },
            modality_availability=availability,
            individual_model_predictions={
                "image": bundle.image.model_probabilities,
                "video": bundle.video.model_probabilities,
                "audio": bundle.audio.model_probabilities,
            },
            forensic_measurements={
                "image": bundle.image.forensic_measurements,
                "video": bundle.video.forensic_measurements,
                "audio": bundle.audio.forensic_measurements,
            },
            cross_modal_evidence=bundle.synchronization.forensic_measurements,
            learned_fusion_result=fusion_out,
            reliability_assessment=reliability,
            uncertainty=unc,
            calibration_status={
                "calibrated": fusion_out.get("calibrated", False),
                "temperature": fusion_out.get("temperature", 1.0),
            },
            decision=decision,
            evidence_provenance={
                "image": bundle.image.metadata.to_dict() if bundle.image.metadata else None,
                "video": bundle.video.metadata.to_dict() if bundle.video.metadata else None,
                "audio": bundle.audio.metadata.to_dict() if bundle.audio.metadata else None,
                "synchronization": bundle.synchronization.metadata.to_dict() if bundle.synchronization.metadata else None,
            },
            attribution=attribution,
            warnings=warnings,
            processing_errors=errors,
            model_versions={
                "multimodal_architecture": fusion_out.get("model_architecture"),
                "checkpoint_path": self.inference_engine.checkpoint_path,
            },
            dataset_training_metadata={
                "manifest_hash": self.inference_engine.ckpt_meta.get("dataset_manifest_hash"),
                "epoch": self.inference_engine.ckpt_meta.get("epoch"),
            },
        )

        if output_dir:
            MultimodalReportGenerator.save_json(
                report, os.path.join(output_dir, "multimodal_forensic_report.json")
            )
        return report
