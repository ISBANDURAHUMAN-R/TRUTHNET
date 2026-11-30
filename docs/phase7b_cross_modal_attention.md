# TRUTHNET Phase 7B — Cross-Modal Attention

## Overview
`ml/multimodal_intelligence/cross_modal_attention.py` provides trainable, batch-first PyTorch cross-attention primitives built on `torch.nn.MultiheadAttention`.

## Modules
1. **`CrossModalAttention`**:
   - Shapes: Query `(B, Lq, D)`, Key `(B, Lk, D)`, Value `(B, Lk, D)` -> Output `(B, Lq, D)`.
   - Validates `embed_dim % num_heads == 0`, 3D shapes, matching batch sizes, and finite values.
   - Safe fully-masked key guard: if a row has zero valid keys, position `0` is temporarily unmasked during MHA to avoid NaN softmax, and the attention residual is multiplied by `0.0` for that row.
   - `return_attention=False` by default so attention weight matrices are not retained unless requested.
2. **`BidirectionalCrossModalAttention`**:
   - Visual queries attending to audio keys/values (`vis_to_aud`) and audio queries attending to visual keys/values (`aud_to_vis`), preserving separate modality representations.
3. **`TemporalCrossModalAttention`**:
   - Uses `TimestampPositionalEncoding` when timestamps are provided (`alignment_mode="timestamp_encoded"`), or sequence-level positional encoding when timestamps are absent (`alignment_mode="sequence_level"`).
   - Supports unequal visual and audio sequence lengths (`Tv != Ta`) and padded sequences.

## Scientific Limitations
- Attention weights reflect learned feature weighting, **not** causal explanations or proof of manipulation.
- Phase 7B is an architectural milestone; real-world deepfake detection accuracy requires Phase 7C–7F training and held-out dataset evaluation.
