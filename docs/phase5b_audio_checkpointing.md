# TRUTHNET Phase 5B — Audio Checkpoint Management & Resume

## 1. Atomic Persistence (`audio_checkpoint_manager.py`)
`AudioCheckpointManager` writes `latest.pt` and `best.pt` atomically (`.tmp` $\rightarrow$ `os.replace`) alongside `metadata.json`.
A checkpoint is marked `"trained": true` **only** after at least one completed training epoch (`epoch >= 1`).

## 2. Saved State
- `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`
- `epoch`, `best_metric`, `early_stopping_counter`, `training_history`
- `model_architecture`, `class_mapping` (`{"BONAFIDE": 0, "SPOOF": 1}`), `feature_config` (`target_sample_rate`, `n_fft`, `hop_length`, `n_mels`, `max_time_frames`)
- `training_config`, `manifest_sha256`, `software_version`, `created_utc`
- `python_rng_state`, `numpy_rng_state`, `torch_cpu_rng_state`, `torch_cuda_rng_state`

## 3. Compatibility & Resume Rules
`validate_compatibility()` rejects untrained checkpoints (`trained=False`), corrupted files, mismatched `model_name`, mismatched `class_mapping`, or mismatched `n_mels` / `target_sample_rate`. Resumed runs continue cleanly at `epoch + 1`.
