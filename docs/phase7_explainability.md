# TRUTHNET Phase 7 — Explainability & Attribution

## Implemented Methods (`attribution.py`, `explainability.py`)
- **Gradient × Input** and **Integrated Gradients** over active modality feature tensors (`FeatureAttributionEngine`).
- **Real-Inference Modality Ablation** (`ModalityAblationAnalyzer`): re-runs inference removing each available modality individually and reports `delta_prob_manipulated`. Unavailable modalities are marked `unavailable` and never fabricated.
- **Visualization**: OpenCV horizontal bar chart (`modality_attribution.png`) marking unavailable modalities as `[N/A]`.

## Limitations
- Gradient attributions, ablation deltas, and attention weights describe model sensitivity, **not** causal proof of physical manipulation.
