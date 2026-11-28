# TRUTHNET Phase 3 — Facial Manipulation Forensics Architecture

## 1. Architectural Overview & Phase 2 Preservation
Phase 3 is implemented as an independent forensic analysis layer (`ml/facial_forensics/` and `ml/explainability/`) wrapping the untouched Phase 2 `EfficientNetB0Classifier` baseline (commit `0b9aec8`).

### Module Inventory
- `ml/facial_forensics/config.py`: Configurable thresholds and pipeline parameters (`FacialForensicsConfig`).
- `ml/facial_forensics/face_detector.py`: Pluggable `BaseFaceDetector` with `HaarFaceDetector` CPU fallback and optional MediaPipe extension point. Returns `confidence: None` when uncalibrated.
- `ml/facial_forensics/landmarks.py`: `FacialLandmarkExtractor` capturing eye centers, normalized coordinates, interocular distance, eye-line angle, and aspect ratio. Marks unavailable mesh points explicitly.
- `ml/facial_forensics/face_alignment.py`: `FaceAligner` performing affine rotation around the eye midpoint, recording the $2 \times 3$ transformation matrix, and preserving original images.
- `ml/facial_forensics/face_regions.py`: `FaceRegionExtractor` generating clipped anatomical bounding boxes (`left_eye`, `right_eye`, `nose`, `mouth`, `forehead`, `left_cheek`, `right_cheek`, `jawline`, `face_boundary`) with explicit `unavailable` status when no face is localized.
- `ml/facial_forensics/face_quality.py`: `FaceQualityAssessor` evaluating resolution, Laplacian blur, brightness, and landmark completeness (`suitable`, `limited_quality`, `insufficient_quality`, `no_face_detected`).
- `ml/facial_forensics/boundary_analysis.py`: `BoundaryAnalyzer` computing CIELAB mean color distance, Bhattacharyya histogram divergence, and Sobel gradient ratio $R_g = \frac{\operatorname{mean}(G_{\text{boundary}})}{\operatorname{mean}(G_{\text{interior}}) + \epsilon}$.
- `ml/facial_forensics/frequency_analysis.py`: `FrequencyAnalyzer` computing Hann-windowed 2D FFT low/high-frequency energy ratios and non-DC periodic peak detection.
- `ml/facial_forensics/texture_analysis.py`: `TextureAnalyzer` computing region-wise Laplacian variance and disparity $D_t = \frac{\max(V) - \min(V)}{\operatorname{mean}(V) + \epsilon}$.
- `ml/facial_forensics/artifact_analyzer.py`: Composes boundary, frequency, and texture analyzers.
- `ml/facial_forensics/region_attribution.py`: Maps Grad-CAM activations to anatomical masks as `model_attention_region` rankings.
- `ml/facial_forensics/visualization.py`: Generates up to 8 deterministic PNG inspection artifacts without altering source files.
- `ml/facial_forensics/report_generator.py`: Versioned `1.0` JSON report builder with NaN/Inf sanitization.
- `ml/facial_forensics/forensic_analyzer.py` & `pipeline.py`: `FacialForensicAnalyzer` orchestrator with partial-result resilience and single model load.
- `ml/facial_forensics/analyze_face.py`: CLI entry point.

---

## 2. CLI Usage
```bash
python -m ml.facial_forensics.analyze_face \
    --checkpoint ml/checkpoints/image_classifier/efficientnet_b0/best.pt \
    --image path/to/face.jpg \
    --output-dir reports/phase3_run \
    --device cpu \
    --target-class predicted \
    --pretty-json
```

---

## 3. Scientific Limitations
1. **Exploratory Statistical Indicators**: Boundary color/gradient ratios, 2D FFT high-frequency ratios, and Laplacian variance disparities are exploratory cues, not independently validated deepfake detectors.
2. **Confounding Factors**: JPEG compression, resizing interpolation, lighting gradients, makeup, and shallow depth-of-field can trigger similar statistical variations.
3. **Natural Asymmetry**: Facial asymmetry and ordinary expressions must never be treated as proof of manipulation.
