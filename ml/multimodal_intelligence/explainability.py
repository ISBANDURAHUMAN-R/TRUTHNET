"""
TRUTHNET Phase 7E — Multimodal Explainability Engine
Combines gradient attributions, real-inference modality ablation, and OpenCV summary charts.
Explicitly avoids claiming causal proof from model weights or attention maps.
"""

import os
from typing import Dict, Any, Optional, List
import cv2
import numpy as np
import torch
import torch.nn as nn

from ml.multimodal_intelligence.attribution import FeatureAttributionEngine, ModalityAblationAnalyzer


class MultimodalExplainabilityEngine:
    """Produces attribution summaries, ablation comparisons, and optional OpenCV charts."""

    @staticmethod
    def plot_modality_contributions(
        per_modality_importance: Dict[str, Optional[float]],
        output_path: str,
    ) -> Optional[str]:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        canvas = np.full((320, 560, 3), 255, dtype=np.uint8)
        cv2.putText(canvas, "TRUTHNET Modality Attribution (Non-Causal)", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)

        mods = ["image", "video", "audio", "synchronization"]
        vals = [float(per_modality_importance.get(m) or 0.0) for m in mods]
        max_v = max(vals) if max(vals) > 0 else 1.0

        y = 85
        for mod, raw_val in zip(mods, vals):
            is_avail = per_modality_importance.get(mod) is not None
            label = f"{mod}: {raw_val:.4f}" if is_avail else f"{mod}: unavailable"
            cv2.putText(canvas, label, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
            if is_avail:
                bar_w = int(280 * (raw_val / max_v))
                cv2.rectangle(canvas, (230, y - 16), (230 + bar_w, y + 4), (40, 110, 200), -1)
            else:
                cv2.putText(canvas, "[N/A]", (230, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1)
            y += 55

        cv2.imwrite(output_path, canvas)
        return output_path

    @classmethod
    def explain(
        cls,
        model: nn.Module,
        features: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
        temporal_seq: Optional[torch.Tensor] = None,
        temporal_timestamps: Optional[torch.Tensor] = None,
        temporal_mask: Optional[torch.Tensor] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        grad_attr = FeatureAttributionEngine.gradient_x_input(
            model=model,
            features=features,
            modality_mask=modality_mask,
            temporal_seq=temporal_seq,
            temporal_timestamps=temporal_timestamps,
            temporal_mask=temporal_mask,
        )
        ablation = ModalityAblationAnalyzer.run_ablation(
            model=model,
            features=features,
            modality_mask=modality_mask,
            temporal_seq=temporal_seq,
            temporal_timestamps=temporal_timestamps,
            temporal_mask=temporal_mask,
        )

        visualizations: List[Dict[str, str]] = []
        if output_dir:
            chart_path = os.path.join(output_dir, "modality_attribution.png")
            cls.plot_modality_contributions(grad_attr["per_modality_importance"], chart_path)
            visualizations.append({"type": "modality_attribution_chart", "path": chart_path})

        return {
            "gradient_attribution": grad_attr,
            "modality_ablation": ablation,
            "visualizations": visualizations,
            "disclaimer": "Attributions and ablation sensitivities reflect model behavior, not causal proof of manipulation.",
        }
