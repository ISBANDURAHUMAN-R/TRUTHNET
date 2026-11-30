"""
TRUTHNET Phase 7F — Multimodal Training Engine
Supports CPU/CUDA, deterministic seeds, AdamW, LR scheduling, gradient clipping,
early stopping, training-only normalizer fitting, numerical stability guards, and resume.
"""

import os
import random
from typing import Dict, Any, Optional, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.multimodal_intelligence.dataset import MultimodalManifestDataset, collate_multimodal_batch
from ml.multimodal_intelligence.feature_normalizer import TrainingOnlyFeatureNormalizer
from ml.multimodal_intelligence.feature_encoder import MultimodalFeatureEncoder
from ml.multimodal_intelligence.evidence_fusion import MultimodalFusionLoss, ReliabilityAwareMultimodalFusion
from ml.multimodal_intelligence.models.fusion_mlp import BaselineFusionMLP
from ml.multimodal_intelligence.models.cross_attention_fusion import CrossAttentionFusionModel
from ml.multimodal_intelligence.models.multimodal_transformer import MultimodalTransformer
from ml.multimodal_intelligence.checkpoint_manager import MultimodalCheckpointManager
from ml.multimodal_intelligence.calibration import TemperatureScaler


def build_multimodal_model(arch_config: Dict[str, Any]) -> nn.Module:
    arch = arch_config.get("architecture", "reliability_aware_fusion")
    embed_dim = int(arch_config.get("embed_dim", 128))
    num_heads = int(arch_config.get("num_heads", 4))
    dropout = float(arch_config.get("dropout_rate", 0.2))
    num_classes = int(arch_config.get("num_classes", 2))

    if arch == "baseline_mlp":
        return BaselineFusionMLP(
            hidden_dim=int(arch_config.get("hidden_dim", embed_dim)),
            dropout=dropout,
            num_classes=num_classes,
        )
    if arch == "cross_attention_fusion":
        return CrossAttentionFusionModel(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_classes=num_classes,
        )
    if arch == "multimodal_transformer":
        return MultimodalTransformer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=int(arch_config.get("num_layers", 2)),
            ff_dim=int(arch_config.get("ff_dim", embed_dim * 2)),
            dropout=dropout,
            num_classes=num_classes,
        )
    if arch == "reliability_aware_fusion":
        return ReliabilityAwareMultimodalFusion(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_classes=num_classes,
            use_auxiliary_heads=bool(arch_config.get("use_auxiliary_heads", True)),
        )
    raise ValueError(f"Unsupported multimodal architecture: '{arch}'")


def fit_training_normalizers(train_dataset: MultimodalManifestDataset) -> Dict[str, TrainingOnlyFeatureNormalizer]:
    normalizers: Dict[str, TrainingOnlyFeatureNormalizer] = {}
    if len(train_dataset) == 0:
        return normalizers
    for mod in MultimodalFeatureEncoder.MODALITY_SPECS:
        feats = np.stack([item["features"][mod] for item in train_dataset.encoded_items], axis=0)
        masks = np.stack([item["feature_masks"][mod] for item in train_dataset.encoded_items], axis=0)
        norm = TrainingOnlyFeatureNormalizer()
        norm.fit(feats, valid_mask=masks)
        normalizers[mod] = norm
    train_dataset.apply_normalizers(normalizers)
    return normalizers


class MultimodalTrainingEngine:
    """Reproducible training loop for Phase 7 multimodal models."""

    def __init__(
        self,
        arch_config: Dict[str, Any],
        train_config: Dict[str, Any],
        device: str = "cpu",
    ):
        self.arch_config = dict(arch_config)
        self.train_config = dict(train_config)
        self.device = torch.device(
            "cuda" if (device == "auto" and torch.cuda.is_available()) or device == "cuda" else "cpu"
        )
        seed = int(self.train_config.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.model = build_multimodal_model(self.arch_config).to(self.device)
        self.criterion = MultimodalFusionLoss(
            aux_loss_weight=float(self.train_config.get("aux_loss_weight", 0.2))
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.train_config.get("learning_rate", 1e-3)),
            weight_decay=float(self.train_config.get("weight_decay", 1e-4)),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float, torch.Tensor, torch.Tensor]:
        self.model.train(train)
        total_loss = 0.0
        total_correct = 0
        total_count = 0
        all_logits: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []

        grad_clip = float(self.train_config.get("grad_clip_norm", 1.0))

        for batch in loader:
            labels = batch["labels"]
            if train:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(train):
                out = self.model(
                    features=batch["features"],
                    modality_mask=batch["modality_mask"],
                    temporal_seq=batch["temporal"]["sequence"],
                    temporal_timestamps=batch["temporal"]["timestamps"],
                    temporal_mask=batch["temporal"]["valid_mask"],
                )
                loss = self.criterion(out, labels, modality_mask=batch["modality_mask"])
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training/validation loss encountered.")

                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                    self.optimizer.step()

            bsz = labels.shape[0]
            total_loss += float(loss.item()) * bsz
            preds = torch.argmax(out["logits"], dim=-1)
            total_correct += int((preds == labels).sum().item())
            total_count += bsz
            all_logits.append(out["logits"].detach().cpu())
            all_labels.append(labels.detach().cpu())

        avg_loss = total_loss / max(1, total_count)
        acc = total_correct / max(1, total_count)
        logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.empty((0, 2))
        labels_cat = torch.cat(all_labels, dim=0) if all_labels else torch.empty((0,), dtype=torch.long)
        return avg_loss, acc, logits_cat, labels_cat

    def fit(
        self,
        train_dataset: MultimodalManifestDataset,
        val_dataset: Optional[MultimodalManifestDataset],
        output_dir: str,
        manifest_hash: Optional[str] = None,
        resume_checkpoint: Optional[str] = None,
    ) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        epochs = int(self.train_config.get("epochs", 10))
        batch_size = int(self.train_config.get("batch_size", 16))
        patience = int(self.train_config.get("early_stopping_patience", 5))

        normalizers = fit_training_normalizers(train_dataset)
        if val_dataset is not None and len(val_dataset) > 0:
            val_dataset.apply_normalizers(normalizers)

        start_epoch = 1
        best_val_loss = float("inf")

        if resume_checkpoint:
            ckpt = MultimodalCheckpointManager.load_checkpoint(
                resume_checkpoint, model=self.model, require_trained=False, map_location=str(self.device)
            )
            if ckpt.get("optimizer_state_dict"):
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scheduler_state_dict"):
                self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_loss = float(ckpt.get("best_metric", float("inf")))

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda items: collate_multimodal_batch(items, device=str(self.device)),
        )
        val_loader = (
            DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=lambda items: collate_multimodal_batch(items, device=str(self.device)),
            )
            if val_dataset is not None and len(val_dataset) > 0
            else None
        )

        feature_dims = {k: len(v) for k, v in MultimodalFeatureEncoder.MODALITY_SPECS.items()}
        norm_state = {k: v.state_dict() for k, v in normalizers.items()}
        best_ckpt_path = os.path.join(output_dir, "best_multimodal.pt")
        history: List[Dict[str, Any]] = []
        no_improve = 0
        last_val_logits = None
        last_val_labels = None

        for epoch in range(start_epoch, epochs + 1):
            tr_loss, tr_acc, _, _ = self._run_epoch(train_loader, train=True)
            if val_loader is not None:
                va_loss, va_acc, va_logits, va_labels = self._run_epoch(val_loader, train=False)
                last_val_logits, last_val_labels = va_logits, va_labels
                self.scheduler.step(va_loss)
                monitor_loss = va_loss
            else:
                va_loss, va_acc = None, None
                monitor_loss = tr_loss

            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 6) if va_loss is not None else None,
                "val_acc": round(va_acc, 4) if va_acc is not None else None,
            })

            if monitor_loss < best_val_loss:
                best_val_loss = monitor_loss
                no_improve = 0
                cal_meta = {"fitted": False, "temperature": 1.0}
                if last_val_logits is not None and last_val_logits.shape[0] >= 2:
                    scaler = TemperatureScaler()
                    cal_meta = scaler.fit(last_val_logits, last_val_labels, split_name="validation")

                MultimodalCheckpointManager.save_checkpoint(
                    path=best_ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    best_metric=best_val_loss,
                    arch_config=self.arch_config,
                    feature_dims=feature_dims,
                    normalizers_state=norm_state,
                    manifest_hash=manifest_hash,
                    training_config=self.train_config,
                    calibration_meta=cal_meta,
                    trained=True,
                )
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        return {
            "best_checkpoint": best_ckpt_path if os.path.exists(best_ckpt_path) else None,
            "best_loss": best_val_loss,
            "epochs_completed": len(history),
            "history": history,
        }
