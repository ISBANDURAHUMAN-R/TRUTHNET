# TRUTHNET Phase 7B — Multimodal Transformer Architecture

## Architecture (`ml/multimodal_intelligence/multimodal_transformer.py`)
`MultimodalTransformer` processes Phase 7A encoded batches:
1. **Modality Projections**: Linear + LayerNorm + GELU projections for `image` (9-dim), `video` (8-dim), `audio` (12-dim), `synchronization` (7-dim), and optional `temporal_seq` (`(B, T, 4)`).
2. **Modality & Availability Embeddings**:
   - `modality_type_emb`: distinguishes `image`, `video`, `audio`, `synchronization`, and `temporal_frame` tokens.
   - `availability_emb`: explicitly encodes `available (1)` vs `unavailable (0)` so missing modalities are never represented as unmarked zeros.
3. **Timestamp Encoding**: Continuous `TimestampPositionalEncoding` added to temporal frame tokens.
4. **Bidirectional Cross-Modal Attention**: Visual <-> Audio interaction before transformer encoding.
5. **Transformer Encoder & Mask-Aware Pooling**: `nn.TransformerEncoder` with safe all-masked row guards, followed by masked mean pooling and a 2-class linear head.
6. **All-Unavailable Guard**: When all modalities are unavailable for a sample (`is_available == False`), pooled representation and logits are zeroed rather than emitting a fabricated prediction.

## Complexity & CPU Compatibility
- Self-attention over `L = 4 + T` tokens scales as $O(L^2 \cdot D)$ with `max_temporal_tokens=64` (default `embed_dim=128`, `num_heads=4`, `num_layers=2`), remaining lightweight and fast on CPU.
