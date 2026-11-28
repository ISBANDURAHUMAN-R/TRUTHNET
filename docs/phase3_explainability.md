# TRUTHNET Phase 3 — Explainable AI (Grad-CAM)

## 1. Mathematical Formulation
Implemented in `ml/explainability/grad_cam.py` (`GradCAM`) targeting `model.backbone.features[-1]` of Phase 2's `EfficientNetB0Classifier`:

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \operatorname{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

$$H = \frac{L - \min(L)}{\max(L) - \min(L) + \epsilon}$$

The activation map is upsampled via bilinear interpolation to `(224, 224)` and normalized to `[0.0, 1.0]`.

---

## 2. External Hook Lifecycle
- Hooks (`register_forward_hook` and `register_full_backward_hook`) are registered only during `GradCAM.explain()`.
- A `try ... finally` block guarantees `handle.remove()`, gradient clearing (`zero_grad(set_to_none=True)`), and restoration of the model's prior `training`/`eval` mode even if an exception occurs.
- Phase 2 weights and architecture remain 100% unmodified.

---

## 3. Model Attention vs. Forensic Evidence
- **Region Attribution**: `RegionAttributionMapper` ranks anatomical zones strictly under the label `model_attention_region` (never `confirmed_fake_region`).
- **Interpretation Warning**: Grad-CAM highlights pixels that influenced the classifier's logit for the selected target class (`REAL = 0` or `FAKE = 1`). It does **not** prove physical manipulation, nor does an unhighlighted region prove authenticity.
