# TRUTHNET Phase 3 — Explainable AI (Grad-CAM)

## 1. Grad-CAM Architecture & Hook Lifecycle
Implemented in `ml/explainability/grad_cam.py` (`GradCAM`):
- Hooks externally onto the final convolutional stage of Phase 2's `EfficientNetB0Classifier` (`model.backbone.features[-1]`) using `register_forward_hook` and `register_full_backward_hook`.
- Computes gradients of the target logit $y^c$ (`0 = REAL`, `1 = FAKE`) with respect to feature map activations $A^k$:
  $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \quad L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
- Upsamples $L_{\text{Grad-CAM}}^c$ via bilinear interpolation to $224 \times 224$ and normalizes to $[0.0, 1.0]$.
- **Memory Safety**: Every forward/backward pass wraps hook registration in a `try ... finally` block that calls `handle.remove()` and clears gradients immediately.

---

## 2. Regional Attribution & Visualization
- `GradCAM.attribute_regions(heatmap, regions)` aggregates mean and peak Grad-CAM activation intensities inside each anatomical bounding box (`left_eye`, `right_eye`, `nose`, `mouth`, `jawline_boundary`, `forehead_cheeks`).
- `GradCAM.save_heatmap_overlay(...)` blends a `COLORMAP_JET` activation map onto the aligned RGB face image.

---

## 3. Attention Maps vs. Verified Forensic Evidence
- **Model Attention $\neq$ Proof**: Grad-CAM visualizes which spatial regions influenced the neural classifier's output logits. It does **not** prove physical manipulation on its own.
- **Unfitted Baseline Caveat**: Until Phase 2's EfficientNet-B0 weights are trained on a real deepfake dataset, Grad-CAM maps reflect ImageNet-pretrained or initialized feature responses rather than learned forgery cues.
