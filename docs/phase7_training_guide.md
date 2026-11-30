# TRUTHNET Phase 7 — Training Guide

## CLI Usage
Validate a manifest before training:
```bash
python scripts/train_multimodal.py --config experiments/configs/multimodal_fusion.yaml --manifest path/to/manifest.json --validate-only
```

Run a 2-epoch CPU smoke test:
```bash
python scripts/train_multimodal.py --config experiments/configs/multimodal_fusion.yaml --manifest path/to/manifest.json --smoke-test --output experiments/smoke_run
```

## Supported Architectures
- `baseline_mlp` (`BaselineFusionMLP`)
- `cross_attention_fusion` (`CrossAttentionFusionModel`)
- `multimodal_transformer` (`MultimodalTransformer`)
- `reliability_aware_fusion` (`ReliabilityAwareMultimodalFusion`)

## Checkpointing
`MultimodalCheckpointManager` writes checkpoints atomically and preserves model/optimizer/scheduler states, `TrainingOnlyFeatureNormalizer` parameters, `TemperatureScaler` calibration metadata, manifest SHA-256, and architecture config.
