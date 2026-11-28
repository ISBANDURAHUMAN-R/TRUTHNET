# TRUTHNET — Research Methodology & Evaluation Standards

## 1. Scientific Principles & Forensics Standards

TRUTHNET adheres to strict digital forensics and statistical machine learning guidelines:
1. **Never Claim Infallibility**: Deepfake detection is an adversarial statistical problem. The system outputs evidence-based probability estimates and confidence intervals, categorizing results into:
   - `NO STRONG MANIPULATION SIGNALS DETECTED`
   - `SUSPICIOUS MANIPULATION SIGNALS`
   - `INCONCLUSIVE`
2. **Chain of Custody**: Every analyzed media file is identified by its immutable SHA-256 hash. The original media is never altered.
3. **No Fabricated Evidence**: Models report raw logits, temperature-calibrated probabilities, and explicit uncertainty metrics. Disagreements between modalities are explicitly surfaced rather than concealed behind arbitrary manual averages.

---

## 2. Quantitative Evaluation Metrics

Every model experiment in TRUTHNET is evaluated against standard machine learning metrics:

$$
\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

$$
\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}
$$

$$
F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

- **ROC-AUC (Receiver Operating Characteristic - Area Under Curve)**: Threshold-independent ranking performance.
- **PR-AUC (Precision-Recall Area Under Curve)**: Critical for class-imbalanced forensic workloads.
- **EER (Equal Error Rate)**: The operating threshold where False Acceptance Rate equals False Rejection Rate ($\text{FPR} = \text{FNR}$).
- **Brier Score & Expected Calibration Error (ECE)**: Measures whether predicted probabilities represent true statistical frequencies:
  $$
  \text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2
  $$

---

## 3. Cross-Dataset Generalization Protocol

Models evaluated solely on their training distribution tend to memorize camera sensor noise, compression patterns, and dataset-specific artifacts. TRUTHNET mandates cross-dataset benchmarks:
1. **Source Training Domain**: FaceForensics++ (c23).
2. **Target Unseen Evaluation Domains**:
   - Celeb-DF (v2) (High visual quality, unseen generator architecture).
   - WildDeepfake (In-the-wild internet deepfakes with arbitrary compression).
3. **Generalization Degradation Metric**:
   $$
   \Delta_{\text{gen}} = \text{AUC}_{\text{in-domain}} - \text{AUC}_{\text{cross-domain}}
   $$

---

## 4. Perturbation & Robustness Testing

Prior to deployment, models undergo automated perturbation testing across 6 distortion categories:
- **JPEG Compression**: Quality factors $Q \in \{30, 50, 70, 90\}$.
- **Gaussian Noise**: $\sigma \in \{0.01, 0.03, 0.05\}$.
- **Gaussian Blur**: Kernel sizes $k \in \{3, 5, 7\}$.
- **Spatial Resizing & Downsampling**: Scale factors $s \in \{0.5, 0.75\}$.
- **Brightness & Contrast Jitter**: $\pm 20\%$.
- **Frame-Rate Reduction (Video)**: Sub-sampling from 30 FPS to 10 FPS.

---

## 5. Explainable AI (XAI) Criteria

Explainability is essential for forensic defensibility:
- **Grad-CAM (Gradient-weighted Class Activation Mapping)**: Computes gradients of the target class score with respect to the final convolutional feature maps, identifying spatial regions that drove the model's suspicion.
- **Forensic Caveat**: Explainability heatmaps visualize where the neural network focused its attention; they do not by themselves constitute definitive legal proof of synthetic alteration.
