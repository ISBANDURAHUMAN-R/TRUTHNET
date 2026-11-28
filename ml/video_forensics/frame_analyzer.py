"""
TRUTHNET Phase 4 — Frame Analyzer
Reuses Phase 2 ImageInferenceService and Phase 3 FacialForensicAnalyzer
through their existing public interfaces with a single loaded model instance.
"""

import os
import tempfile
from typing import Dict, Any, Optional
from PIL import Image

from ml.facial_forensics.pipeline import FacialForensicAnalyzer
from ml.video_forensics.config import VideoForensicsConfig


class FrameAnalyzer:
    """
    Runs Phase 2 image classification on sampled frames and Phase 3
    facial forensics on selected frames without duplicating model weights.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[VideoForensicsConfig] = None
    ):
        self.config = config or VideoForensicsConfig()
        self.checkpoint_path = checkpoint_path

        # Single Phase 3 analyzer instance (holds one Phase 2 ImageInferenceService)
        self.facial_analyzer = FacialForensicAnalyzer(
            checkpoint_path=checkpoint_path,
            device=self.config.device
        )
        self.inference_service = self.facial_analyzer.inference_service
        self.face_detector = self.facial_analyzer.face_detector

    def analyze_frame(
        self,
        frame_record: Dict[str, Any],
        quality_result: Dict[str, Any],
        run_phase3_forensics: bool = False,
        vis_output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes frame-level classification and face detection.
        Optionally invokes full Phase 3 facial forensics on selected frames.
        """
        q_status = quality_result["status"]
        rgb = frame_record.get("rgb_array")

        if q_status in ("decode_error", "unusable") or rgb is None:
            return {
                "inference_status": "skipped",
                "skip_reason": f"Quality status: {q_status}",
                "predicted_class": None,
                "predicted_class_id": None,
                "probabilities": {"real": None, "fake": None},
                "raw_logits": None,
                "model_version": None,
                "checkpoint_epoch": None,
                "faces": [],
                "phase3_forensics": None
            }

        if frame_record.get("duplicate", False):
            return {
                "inference_status": "skipped_duplicate",
                "skip_reason": f"Duplicate of previous sampled frame (MAD={frame_record.get('duplicate_mad')})",
                "predicted_class": None,
                "predicted_class_id": None,
                "probabilities": {"real": None, "fake": None},
                "raw_logits": None,
                "model_version": None,
                "checkpoint_epoch": None,
                "faces": [],
                "phase3_forensics": None
            }

        # 1. Phase 2 frame-level classification (REAL=0, FAKE=1)
        try:
            pil_img = Image.fromarray(rgb)
            clf = self.inference_service.predict_image(pil_img)
            inf_status = "success"
            inf_error = None
        except Exception as e:
            return {
                "inference_status": "failed",
                "skip_reason": str(e),
                "predicted_class": None,
                "predicted_class_id": None,
                "probabilities": {"real": None, "fake": None},
                "raw_logits": None,
                "model_version": None,
                "checkpoint_epoch": None,
                "faces": [],
                "phase3_forensics": None
            }

        # 2. Face detection for tracking across frames
        try:
            det = self.face_detector.detect(rgb)
            faces = det.get("faces", [])
        except Exception:
            faces = []

        # 3. Optional Phase 3 facial forensics on selected frames via existing interface
        phase3_summary = None
        if run_phase3_forensics:
            try:
                with tempfile.TemporaryDirectory() as td:
                    tmp_frame = os.path.join(td, f"{frame_record['frame_id']}.png")
                    Image.fromarray(rgb).save(tmp_frame, format="PNG")
                    frame_vis_dir = (
                        os.path.join(vis_output_dir, frame_record["frame_id"])
                        if (vis_output_dir and self.config.generate_visualizations)
                        else None
                    )
                    p3 = self.facial_analyzer.analyze(
                        image_path=tmp_frame,
                        output_dir=frame_vis_dir,
                        target_class="predicted",
                        enable_gradcam=self.config.enable_gradcam,
                        enable_artifacts=True,
                        generate_visualizations=bool(frame_vis_dir)
                    )
                    phase3_summary = {
                        "analysis_status": p3["analysis_status"],
                        "faces_detected": p3["faces_detected"],
                        "quality_status": p3["quality_assessment"].get("status"),
                        "grad_cam_status": p3["grad_cam_summary"].get("status"),
                        "top_attended_regions": p3["grad_cam_summary"].get("region_attributions", [])[:3],
                        "boundary_lab_distance": p3["artifact_metrics"].get("boundary_analysis", {}).get("color_consistency", {}).get("mean_lab_distance"),
                        "boundary_gradient_ratio": p3["artifact_metrics"].get("boundary_analysis", {}).get("gradient_analysis", {}).get("boundary_gradient_ratio"),
                        "fft_high_freq_ratio": p3["artifact_metrics"].get("frequency_analysis", {}).get("fft", {}).get("high_frequency_energy_ratio"),
                        "texture_disparity": p3["artifact_metrics"].get("texture_analysis", {}).get("texture_variance_disparity"),
                        "heatmap_path": p3["grad_cam_summary"].get("heatmap_path")
                    }
            except Exception as e:
                phase3_summary = {"analysis_status": "failed", "error": str(e)}

        return {
            "inference_status": inf_status,
            "skip_reason": inf_error,
            "predicted_class": clf["predicted_class"],
            "predicted_class_id": clf["predicted_class_id"],
            "probabilities": clf["probabilities"],
            "raw_logits": clf["raw_logits"],
            "inference_duration_ms": clf["inference_duration_ms"],
            "model_version": clf["model_version"],
            "checkpoint_epoch": clf["checkpoint_epoch"],
            "faces": faces,
            "phase3_forensics": phase3_summary
        }
