"""
TRUTHNET Phase 5B — Audio Classifier Training CLI
Validates dataset manifests, enforces speaker-disjoint splits, trains LogMelAudioCNN,
persists atomic checkpoints & history, and supports resuming interrupted runs.

Usage:
  python scripts/train_audio_classifier.py \
    --manifest data/manifests/audio_manifest.json \
    --config experiments/configs/audio_cnn.yaml \
    --output ml/checkpoints/audio_classifier \
    --device cpu
"""

import os
import sys
import json
import argparse
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.datasets.dataset_manifest import DatasetManifest
from ml.audio_forensics.config import AudioForensicsConfig
from ml.audio_forensics.audio_dataset import ForensicAudioDataset
from ml.audio_forensics.audio_dataset_validator import validate_audio_manifest
from ml.audio_forensics.audio_training_engine import AudioTrainingEngine, AudioTrainingConfig


ALLOWED_TOP_KEYS = {"model", "features", "dataset", "training", "early_stopping", "checkpointing"}


def load_yaml_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    unknown = set(cfg.keys()) - ALLOWED_TOP_KEYS
    if unknown:
        raise ValueError(f"Unknown configuration sections in {config_path}: {sorted(unknown)}")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Phase 5B — Train Audio Deepfake Classifier")
    parser.add_argument("--manifest", type=str, required=True, help="Path to audio dataset manifest JSON.")
    parser.add_argument("--config", type=str, default="experiments/configs/audio_cnn.yaml", help="Path to YAML config.")
    parser.add_argument("--output", type=str, default=None, help="Checkpoint & history output directory.")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda", "auto"], help="Execution device.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--resume", action="store_true", help="Resume from <output>/latest.pt.")
    parser.add_argument("--resume-checkpoint", type=str, default=None, help="Explicit checkpoint path to resume from.")
    parser.add_argument("--no-strict-speaker-disjoint", action="store_true", help="Allow unverified speaker splits.")
    parser.add_argument("--validate-only", action="store_true", help="Validate manifest and exit without training.")
    args = parser.parse_args()

    try:
        cfg_yaml = load_yaml_config(args.config)
    except Exception as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(1)

    strict_disjoint = (
        False if args.no_strict_speaker_disjoint
        else bool(cfg_yaml.get("dataset", {}).get("strict_speaker_disjoint", True))
    )

    val_report = validate_audio_manifest(
        manifest_path=args.manifest,
        strict_speaker_disjoint=strict_disjoint,
        check_files=True
    )

    if args.validate_only:
        print(json.dumps(val_report, indent=2))
        sys.exit(0 if val_report.get("valid") else 1)

    if not val_report.get("valid"):
        print("Dataset validation failed. Refusing to start training:", file=sys.stderr)
        print(json.dumps(val_report, indent=2), file=sys.stderr)
        sys.exit(1)

    m_cfg = cfg_yaml.get("model", {})
    f_cfg = cfg_yaml.get("features", {})
    d_cfg = cfg_yaml.get("dataset", {})
    t_cfg = cfg_yaml.get("training", {})
    e_cfg = cfg_yaml.get("early_stopping", {})
    c_cfg = cfg_yaml.get("checkpointing", {})

    ckpt_dir = args.output or c_cfg.get("checkpoint_dir", "ml/checkpoints/audio_classifier")
    batch_size = args.batch_size or int(d_cfg.get("batch_size", 16))
    num_workers = args.workers if args.workers is not None else int(d_cfg.get("num_workers", 0))

    train_config = AudioTrainingConfig(
        model_name=m_cfg.get("name", "logmel_cnn"),
        num_classes=int(m_cfg.get("num_classes", 2)),
        dropout_rate=float(m_cfg.get("dropout_rate", 0.3)),
        target_sample_rate=int(f_cfg.get("target_sample_rate", 16000)),
        n_fft=int(f_cfg.get("n_fft", 1024)),
        hop_length=int(f_cfg.get("hop_length", 256)),
        n_mels=int(f_cfg.get("n_mels", 80)),
        max_time_frames=int(f_cfg.get("max_time_frames", 188)),
        batch_size=batch_size,
        epochs=args.epochs or int(t_cfg.get("epochs", 20)),
        optimizer=t_cfg.get("optimizer", "AdamW"),
        learning_rate=float(t_cfg.get("learning_rate", 0.0005)),
        weight_decay=float(t_cfg.get("weight_decay", 0.0001)),
        scheduler=t_cfg.get("scheduler", "ReduceLROnPlateau"),
        scheduler_factor=float(t_cfg.get("scheduler_factor", 0.5)),
        scheduler_patience=int(t_cfg.get("scheduler_patience", 2)),
        gradient_clipping=float(t_cfg.get("gradient_clipping", 1.0)),
        seed=args.seed if args.seed is not None else int(t_cfg.get("seed", 42)),
        device=args.device or t_cfg.get("device", "auto"),
        num_workers=num_workers,
        early_stopping_enabled=bool(e_cfg.get("enabled", True)),
        early_stopping_metric=e_cfg.get("metric", "val_loss"),
        early_stopping_mode=e_cfg.get("mode", "min"),
        early_stopping_patience=int(e_cfg.get("patience", 5)),
        early_stopping_min_delta=float(e_cfg.get("min_delta", 0.0001)),
        early_stopping_min_epochs=int(e_cfg.get("min_epochs", 3)),
        checkpoint_dir=ckpt_dir,
        manifest_sha256=val_report.get("manifest_sha256")
    )

    manifest = DatasetManifest.load_json(args.manifest)
    audio_cfg = AudioForensicsConfig(
        target_sample_rate=train_config.target_sample_rate,
        n_fft=train_config.n_fft,
        hop_length=train_config.hop_length,
        n_mels=train_config.n_mels
    )

    train_ds = ForensicAudioDataset.from_manifest(manifest, split="train", config=audio_cfg)
    val_ds = ForensicAudioDataset.from_manifest(manifest, split="val", config=audio_cfg)
    if len(train_ds) == 0 or len(val_ds) == 0:
        print(f"Error: Both train ({len(train_ds)}) and val ({len(val_ds)}) splits must be non-empty.", file=sys.stderr)
        sys.exit(1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    resume_path = args.resume_checkpoint
    if args.resume and not resume_path:
        resume_path = os.path.join(ckpt_dir, "latest.pt")

    try:
        engine = AudioTrainingEngine(config=train_config)
        summary = engine.fit(train_loader=train_loader, val_loader=val_loader, resume_checkpoint=resume_path)
        print("\nTRUTHNET PHASE 5B — AUDIO TRAINING SUMMARY\n")
        print(f"Device: {summary['device']} | Epochs completed: {summary['epochs_completed']}")
        print(f"Best epoch: {summary['best_epoch']} | {summary['best_metric_name']}: {summary['best_metric_value']}")
        print(f"Stopped early: {summary['stopped_early']} | Checkpoints: {ckpt_dir}\n")
    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
