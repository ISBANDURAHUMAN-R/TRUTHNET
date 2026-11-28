"""
TRUTHNET Phase 3 — Facial Region Attribution Mapper
Maps Grad-CAM activation heatmaps onto anatomical facial region masks.
Ranks regions strictly as 'model_attention_region' (never 'confirmed_fake_region').
"""

from typing import Dict, Any, List
import numpy as np


class RegionAttributionMapper:
    """Computes mean, peak, total, and relative Grad-CAM activation across anatomical regions."""

    def map_attributions(
        self,
        heatmap: np.ndarray,
        region_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        regions = region_result.get("regions", {})
        unavailable = list(region_result.get("unavailable_regions", []))

        if heatmap is None or not regions:
            return {
                "status": "unavailable",
                "ranked_attention_regions": [],
                "unavailable_regions": unavailable,
                "note": "Region attribution unavailable without valid facial region masks."
            }

        raw_entries: List[Dict[str, Any]] = []
        total_sum = 0.0

        for name, info in regions.items():
            x1, y1, x2, y2 = info["bbox"]
            patch = heatmap[y1:y2, x1:x2]
            if patch.size == 0:
                unavailable.append(name)
                continue

            patch_sum = float(np.sum(patch))
            total_sum += patch_sum
            raw_entries.append({
                "model_attention_region": name,
                "mean_activation": round(float(np.mean(patch)), 4),
                "max_activation": round(float(np.max(patch)), 4),
                "total_activation": round(patch_sum, 4)
            })

        for entry in raw_entries:
            rel = entry["total_activation"] / total_sum if total_sum > 1e-8 else 0.0
            entry["relative_activation_share"] = round(rel, 4)

        # Rank descending by mean_activation
        ranked = sorted(raw_entries, key=lambda e: e["mean_activation"], reverse=True)

        return {
            "status": "success" if ranked else "unavailable",
            "ranked_attention_regions": ranked,
            "unavailable_regions": unavailable,
            "note": "Ranked by neural model attention intensity only; does not confirm physical manipulation."
        }
