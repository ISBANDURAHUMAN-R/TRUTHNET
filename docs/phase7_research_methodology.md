# TRUTHNET Phase 7 — Research Methodology

## Scientific Principles
- **Separation of Evidence:** Neural model predictions (`logits`, `probabilities`), signal-processing measurements (`forensic_measurements`), quality indicators (`quality_measurements`), and provenance (`FeatureMetadata`) are stored separately.
- **No Fabricated Predictions:** Missing, failed, or untrained modalities are explicitly tracked and never converted into synthetic probabilities.
- **Leakage Prevention:** `MultimodalDatasetValidator` enforces subject-disjoint splits, duplicate `content_hash` checks across splits, and label/file integrity. `TrainingOnlyFeatureNormalizer` fits strictly on training split data.
