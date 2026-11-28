# TRUTHNET Phase 3 — Facial Manipulation Analysis

## 1. Overview & Phase 2 Isolation
Phase 3 operates as an independent module (`ml/facial_forensics/`) alongside the Phase 2 `EfficientNetB0Classifier` baseline (`0b9aec8`). No Phase 2 model architecture, training engine, or checkpoint management files were altered.

---

## 2. Facial Landmark Extraction & Alignment
Implemented in `ml/facial_forensics/landmarks.py` (`FacialLandmarkExtractor`):
- **Face & Eye Localization**: Detects primary facial bounding boxes and eye centers via OpenCV Haar cascades.
- **Affine Alignment**: Computes the inter-ocular angle and rotates the image so the eye line is horizontal prior to cropping to $224 \times 224$.
- **Anatomical Region Mapping**: Maps aligned $224 \times 224$ coordinates to `left_eye`, `right_eye`, `nose`, `mouth`, `jawline_boundary`, and `forehead_cheeks`.
- **No-Face Fallback**: When no frontal face is detected, falls back cleanly to full-frame spatial regions without crashing.

---

## 3. Exploratory Physical & Frequency Indicators
Implemented in `ml/facial_forensics/artifact_analyzer.py` (`FacialArtifactAnalyzer`):

1. **Boundary Blending Discontinuity**:
   - `boundary_lab_color_delta`: Euclidean distance in perceptual CIELAB color space between the inner face oval and outer perimeter band.
   - `boundary_seam_gradient_ratio`: Ratio of mean Sobel gradient magnitude along the blending seam relative to the inner face.
2. **2D FFT High-Frequency Energy Ratio**:
   - Applies a 2D Hann window, computes the centered 2D Fast Fourier Transform power spectrum, and measures the fraction of spectral energy outside $0.5 \cdot r_{\max}$.
3. **Local Texture Sharpness Disparity**:
   - Computes Laplacian variance across anatomical sub-regions and measures relative variance disparity.

### Scientific Limitations (Mandatory Safeguard)
- **Exploratory Indicators Only**: Boundary color deltas, seam gradients, FFT spectral ratios, and Laplacian variance disparities are **exploratory forensic indicators**, NOT independently validated standalone deepfake detectors.
- **Confounding Factors**: Heavy JPEG compression, studio/side lighting, makeup, shallow depth-of-field, and natural skin texture variations can produce similar statistical shifts.
- **Natural Asymmetry**: Natural facial asymmetry and ordinary expressions must never be treated as proof of synthetic manipulation.
