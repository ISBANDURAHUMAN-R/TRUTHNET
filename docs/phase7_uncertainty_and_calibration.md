# TRUTHNET Phase 7 — Uncertainty & Calibration

## Reliability vs. Uncertainty vs. Probability
- **Reliability (`ReliabilityEstimator`)**: Bounded `[0, 1]` heuristic score reflecting signal completeness, quality, and model availability. Explicitly labeled `estimator_type: "heuristic"` and never equated with authenticity.
- **Uncertainty (`UncertaintyEstimator`)**: Predictive Shannon entropy, normalized entropy, max softmax probability, confidence margin, and optional Monte Carlo Dropout epistemic standard deviation.
- **Calibration (`TemperatureScaler`)**: Post-hoc temperature scaling fitted strictly on validation logits (`split_name="test"` is rejected).
- **Decision Categories (`MultimodalDecisionEngine`)**: `likely_authentic`, `likely_manipulated`, `inconclusive`, `insufficient_evidence`, `analysis_unavailable` — probabilistic triage categories, never legal proof.
