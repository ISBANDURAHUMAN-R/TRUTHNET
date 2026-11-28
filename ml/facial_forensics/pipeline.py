"""
TRUTHNET Phase 3 — Unified Facial Forensics & Explainability Pipeline
Integrates Phase 2 ImageInferenceService (unchanged), FacialLandmarkExtractor,
FacialArtifactAnalyzer, and GradCAM into a structured, non-destructive forensic workflow.
"""

import os
from typing import Dict, Any, Optional
from PIL import Image
import torch

from ml.preprocessing.image_preprocessor import ImagePreprocessor
from ml.inference.predict_image import ImageInferenceService
from ml.facial_forensics.landmarks import FacialLandmarkExtractor
from ml.facial_forensics.artifact_analyzer import FacialArtifactAnalyzer
from ml.explainability.grad_cam import GradCAM


class FacialForensicsPipeline:
    """
    Independent Phase 3 facial forensics & explainability pipeline operating
    alongside Phase 2's EfficientNet-B0 classifier.
    """

    def __init__(self, checkpoint_path: str, device: str = "auto"):
        self.inference_service = ImageInferenceService(checkpoint_path=checkpoint_path, device=device)
        self.landmark_extractor = FacialLandmarkExtractor(target_size=(224, 224))
        self.artifact_analyzer = FacialArtifactAnalyzer()
        self.grad_cam = GradCAM(model=self.inference_service.model)

    def analyze(
        self,
        image_path: str,
        output_dir: Optional[str] = None,
        target_class: Optional[int] = 1
    ) -> Dict[str, Any]:
        """
        Runs full facial forensics & XAI analysis on an input image:
        1. File integrity & SHA-256 checksum
        2. Phase 2 classifier inference (untouched baseline)
        3. Facial landmark detection, eye alignment, & anatomical regions
        4. Exploratory boundary blending, 2D FFT, and texture variance indicators
        5. Grad-CAM spatial heatmap & anatomical region attribution
        """
        # 1. File validation & SHA-256
        meta = ImagePreprocessor.validate_file(image_path)

        # 2. Phase 2 Classification
        classifier_result = self.inference_service.predict_image(image_path)

        # 3. Facial Landmarks & Alignment
        rgb_image = self.landmark_extractor.load_rgb(image_path)
        detection = self.landmark_extractor.detect_faces_and_eyes(rgb_image)
        aligned_rgb, face_found = self.landmark_extractor.align_and_crop_face(rgb_image, detection)
        regions = self.landmark_extractor.get_anatomical_regions(face_found=face_found)

        # 4. Exploratory Physical & Frequency Indicators
        artifact_metrics = self.artifact_analyzer.analyze(aligned_rgb, regions)

        # 5. Grad-CAM Explainability on aligned 224x224 face tensor
        aligned_pil = Image.fromarray(aligned_rgb)
        input_tensor = self.inference_service.transform(aligned_pil).unsqueeze(0).to(
            self.inference_service.device
        )

        effective_target = (
            target_class if target_class is not None else classifier_result["predicted_class_id"]
        )
        heatmap, used_class, _ = self.grad_cam.generate_heatmap(
            input_tensor=input_tensor,
            target_class=effective_target,
            output_size=(224, 224)
        )
        region_attribution = self.grad_cam.attribute_regions(heatmap, regions)

        heatmap_path = None
        landmarks_path = None
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            heatmap_path = os.path.join(output_dir, f"{base_name}_gradcam.png")
            landmarks_path = os.path.join(output_dir, f"{base_name}_landmarks.png")

            self.grad_cam.save_heatmap_overlay(aligned_rgb, heatmap, heatmap_path)
            self.landmark_extractor.draw_landmarks_overlay(aligned_rgb, regions, landmarks_path)

        top_region = next(iter(region_attribution.keys()), None)

        return {
            "image_path": image_path,
            "image_sha256": meta["sha256"],
            "faces_detected": detection["faces_detected"],
            "face_aligned": face_found,
            "alignment_angle_deg": detection["alignment_angle_deg"],
            "classifier_output": classifier_result,
            "grad_cam_attention": {
                "target_class_explained": "FAKE" if used_class == 1 else "REAL",
                "target_class_id": used_class,
                "peak_heatmap_value": round(float(heatmap.max()), 4),
                "top_attended_region": top_region,
                "region_attributions": region_attribution,
                "heatmap_overlay_path": heatmap_path,
                "landmarks_overlay_path": landmarks_path
            },
            "exploratory_artifact_indicators": artifact_metrics,
            "forensic_notes": {
                "attention_vs_evidence": (
                    "Grad-CAM highlights regions that influenced the neural classifier's logits; "
                    "it is a model attention map, not independent physical proof of forgery."
                ),
                "exploratory_cues": (
                    "Boundary blending, 2D FFT high-frequency ratio, and Laplacian variance "
                    "are exploratory statistical indicators affected by compression and lighting."
                ),
                "natural_variation_guard": (
                    "Natural facial asymmetry, normal expressions, and standard camera blur "
                    "do not constitute proof of synthetic manipulation."
                )
            }
        }
