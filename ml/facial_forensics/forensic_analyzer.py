"""
TRUTHNET Phase 3 — Unified Facial Forensic Analyzer
Orchestrates validation, face detection, landmarks, quality assessment, alignment,
region extraction, Phase 2 inference (untouched baseline), Grad-CAM, region attribution,
statistical artifact analysis, visualization, and structured JSON reporting.
"""

import os
import time
from typing import Dict, Any, List, Optional
import numpy as np
from PIL import Image, ImageOps

from ml.preprocessing.image_preprocessor import ImagePreprocessor
from ml.inference.predict_image import ImageInferenceService
from ml.explainability.grad_cam import GradCAM
from ml.facial_forensics.config import FacialForensicsConfig
from ml.facial_forensics.face_detector import create_face_detector, BaseFaceDetector
from ml.facial_forensics.landmarks import FacialLandmarkExtractor
from ml.facial_forensics.face_alignment import FaceAligner
from ml.facial_forensics.face_regions import FaceRegionExtractor
from ml.facial_forensics.face_quality import FaceQualityAssessor
from ml.facial_forensics.artifact_analyzer import FacialArtifactAnalyzer
from ml.facial_forensics.region_attribution import RegionAttributionMapper
from ml.facial_forensics.visualization import ForensicVisualizer
from ml.facial_forensics.report_generator import ForensicReportGenerator


class FacialForensicAnalyzer:
    """
    Independent Phase 3 forensic orchestrator operating around Phase 2's
    ImageInferenceService without modifying EfficientNet-B0 or its weights.
    """

    VERSION = "3.0.0"

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        config: Optional[FacialForensicsConfig] = None,
        face_detector: Optional[BaseFaceDetector] = None
    ):
        self.checkpoint_path = checkpoint_path
        self.config = config or FacialForensicsConfig()

        # Load Phase 2 baseline model ONCE via existing Phase 2 inference service
        self.inference_service = ImageInferenceService(
            checkpoint_path=checkpoint_path,
            device=device,
            image_size=self.config.target_size[0]
        )
        self.grad_cam = GradCAM(
            model=self.inference_service.model,
            target_layer_name=self.config.gradcam_target_layer
        )

        self.face_detector = face_detector or create_face_detector(
            scale_factor=self.config.haar_scale_factor,
            min_neighbors=self.config.haar_min_neighbors,
            min_size=self.config.min_face_size
        )
        self.landmark_extractor = FacialLandmarkExtractor()
        self.face_aligner = FaceAligner(
            output_size=self.config.target_size,
            margin_ratio=self.config.face_margin_ratio,
            min_angle_deg=self.config.min_alignment_angle_deg,
            max_angle_deg=self.config.max_alignment_angle_deg
        )
        self.region_extractor = FaceRegionExtractor()
        self.quality_assessor = FaceQualityAssessor(config=self.config)
        self.artifact_analyzer = FacialArtifactAnalyzer(
            high_freq_radius_ratio=self.config.fft_high_freq_radius_ratio
        )
        self.attribution_mapper = RegionAttributionMapper()
        self.visualizer = ForensicVisualizer(overlay_alpha=self.config.gradcam_overlay_alpha)

    def analyze(
        self,
        image_path: str,
        output_dir: Optional[str] = None,
        target_class: str = "predicted",
        enable_gradcam: bool = True,
        enable_artifacts: bool = True,
        generate_visualizations: bool = True,
        pretty_json: bool = True
    ) -> Dict[str, Any]:
        """
        Executes the full Phase 3 forensic pipeline with partial-result resilience.
        target_class: 'predicted', 'real', or 'fake'.
        """
        t_start = time.perf_counter()
        warnings: List[str] = []

        # 1. File signature validation & SHA-256
        val_meta = ImagePreprocessor.validate_file(image_path)
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            rgb_image = np.array(img.convert("RGB"))
        img_h, img_w = rgb_image.shape[:2]

        # 2. Face detection
        try:
            detection = self.face_detector.detect(rgb_image)
        except Exception as e:
            detection = {"status": "error", "detector": "unknown", "faces": []}
            warnings.append(f"Face detection failed: {e}")

        faces = detection.get("faces", [])
        if not faces:
            warnings.append("No face detected; running full-frame fallback where supported.")

        # 3. Phase 2 baseline classifier inference
        clf_raw = self.inference_service.predict_image(image_path)
        classifier_output = {
            "model": "EfficientNet-B0",
            "model_version": clf_raw.get("model_version"),
            "checkpoint_epoch": clf_raw.get("checkpoint_epoch"),
            "predicted_class": clf_raw.get("predicted_class"),
            "logits": clf_raw.get("raw_logits"),
            "probabilities": clf_raw.get("probabilities"),
            "inference_latency_ms": clf_raw.get("inference_duration_ms")
        }

        # 4. Primary face (or fallback) geometry, alignment, quality, and regions
        primary_face = faces[0] if faces else None
        primary_bbox = primary_face["bbox"] if primary_face else None

        face_analysis_list: List[Dict[str, Any]] = []
        for f in faces:
            lm = self.landmark_extractor.extract(rgb_image, f["bbox"])
            q = self.quality_assessor.assess(rgb_image, f["bbox"], lm.get("completeness", 0.0))
            al = self.face_aligner.align(rgb_image, f["bbox"], lm)
            reg = self.region_extractor.extract_regions(al["aligned_image"], face_detected=True)
            face_analysis_list.append({
                "face_id": f["face_id"],
                "bbox": f["bbox"],
                "confidence": f["confidence"],
                "landmarks": lm,
                "quality_assessment": q,
                "alignment": {
                    "status": al["status"],
                    "rotation_applied": al["rotation_applied"],
                    "rotation_angle_deg": al["rotation_angle_deg"],
                    "affine_matrix": al["affine_matrix"],
                    "crop_bbox": al["crop_bbox"],
                    "reason": al["reason"]
                },
                "regions_status": reg["status"],
                "available_regions": list(reg["regions"].keys()),
                "unavailable_regions": reg["unavailable_regions"]
            })

        if primary_face is not None:
            primary_lm = face_analysis_list[0]["landmarks"]
            primary_quality = face_analysis_list[0]["quality_assessment"]
            primary_align = self.face_aligner.align(rgb_image, primary_bbox, primary_lm)
            aligned_rgb = primary_align["aligned_image"]
            primary_regions = self.region_extractor.extract_regions(aligned_rgb, face_detected=True)
        else:
            primary_lm = None
            primary_quality = self.quality_assessor.assess(rgb_image, None, 0.0)
            primary_align = self.face_aligner.align(rgb_image, None, None)
            aligned_rgb = primary_align["aligned_image"]
            primary_regions = self.region_extractor.extract_regions(aligned_rgb, face_detected=False)

        # 5. Grad-CAM Explainability & Region Attribution
        grad_cam_summary: Dict[str, Any] = {
            "status": "disabled",
            "target_class": None,
            "target_layer": self.config.gradcam_target_layer,
            "peak_activation": None,
            "mean_activation": None,
            "region_attributions": [],
            "heatmap_path": None
        }
        heatmap_np: Optional[np.ndarray] = None

        if enable_gradcam:
            try:
                tc_map = {"real": 0, "fake": 1}
                tc_id = (
                    clf_raw["predicted_class_id"]
                    if target_class == "predicted"
                    else tc_map[target_class.lower()]
                )
                aligned_pil = Image.fromarray(aligned_rgb)
                input_tensor = self.inference_service.transform(aligned_pil).unsqueeze(0).to(
                    self.inference_service.device
                )
                cam_res = self.grad_cam.explain(
                    input_tensor=input_tensor,
                    target_class=tc_id,
                    output_size=self.config.target_size
                )
                heatmap_np = cam_res["heatmap"]
                attr_res = self.attribution_mapper.map_attributions(heatmap_np, primary_regions)
                grad_cam_summary = {
                    "status": "success",
                    "target_class": cam_res["target_class"],
                    "target_class_id": cam_res["target_class_id"],
                    "target_layer": cam_res["target_layer"],
                    "model_id": cam_res["model_id"],
                    "heatmap_shape": cam_res["heatmap_shape"],
                    "peak_activation": cam_res["peak_activation"],
                    "mean_activation": cam_res["mean_activation"],
                    "region_attributions": attr_res["ranked_attention_regions"],
                    "attribution_status": attr_res["status"],
                    "heatmap_path": None
                }
            except Exception as e:
                grad_cam_summary["status"] = "failed"
                warnings.append(f"Grad-CAM execution failed: {e}")

        # 6. Statistical Artifact Analysis
        if enable_artifacts:
            artifact_metrics = self.artifact_analyzer.analyze(
                aligned_rgb=aligned_rgb,
                regions=primary_regions.get("regions", {})
            )
        else:
            artifact_metrics = {
                "status": "disabled",
                "boundary_analysis": {"status": "disabled"},
                "frequency_analysis": {"status": "disabled"},
                "texture_analysis": {"status": "disabled"}
            }

        # 7. Visualizations
        visualizations: List[Dict[str, str]] = []
        if output_dir and generate_visualizations:
            vis_dir = os.path.join(output_dir, "visualizations")
            prefix = os.path.splitext(os.path.basename(image_path))[0]
            visualizations = self.visualizer.generate_all(
                output_dir=vis_dir,
                prefix=prefix,
                rgb_image=rgb_image,
                detection_result=detection,
                landmark_result=primary_lm,
                aligned_rgb=aligned_rgb,
                region_result=primary_regions,
                heatmap=heatmap_np
            )
            for v in visualizations:
                if v["type"] == "gradcam_overlay":
                    grad_cam_summary["heatmap_path"] = v["path"]

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        analysis_status = "completed" if not warnings else "partial"

        reproducibility = {
            "analyzer_version": self.VERSION,
            "checkpoint_path": self.checkpoint_path,
            "device": str(self.inference_service.device),
            "face_detector": detection.get("detector"),
            "total_analysis_latency_ms": total_latency_ms
        }

        report = ForensicReportGenerator.build_report(
            filename=os.path.basename(image_path),
            image_sha256=val_meta["sha256"],
            image_width=img_w,
            image_height=img_h,
            analysis_status=analysis_status,
            faces_detected=len(faces),
            face_analysis=face_analysis_list,
            classifier_output=classifier_output,
            grad_cam_summary=grad_cam_summary,
            artifact_metrics=artifact_metrics,
            quality_assessment=primary_quality,
            visualizations=visualizations,
            warnings=warnings,
            reproducibility=reproducibility
        )

        if output_dir:
            report_path = os.path.join(output_dir, "report.json")
            ForensicReportGenerator.save_json(report, report_path, pretty=pretty_json)
            report["report_path"] = report_path

        return report
