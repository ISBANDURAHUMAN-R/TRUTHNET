"""
TRUTHNET Phase 5 — Audio-Level Evidence Aggregator
Summarizes acoustic features, segment quality, spectral/temporal observations,
and model predictions (only when a valid trained checkpoint exists).
"""

from typing import Dict, Any, List
import numpy as np


class AudioEvidenceAggregator:
    """Aggregates segment-level acoustic and model evidence without fabricating verdicts."""

    def aggregate(
        self,
        metadata: Dict[str, Any],
        quality_overall: Dict[str, Any],
        segment_records: List[Dict[str, Any]],
        artifact_results: Dict[str, Any],
        model_available: bool
    ) -> Dict[str, Any]:
        total_segments = len(segment_records)
        analyzed_segments = [s for s in segment_records if s.get("features_summary") is not None]
        skipped_segments = [s for s in segment_records if s.get("status") == "skipped_silence"]
        failed_segments = [s for s in segment_records if s.get("status") == "failed"]

        # Acoustic feature summaries across valid segments
        if analyzed_segments:
            rms_vals = [s["features_summary"]["time_domain"]["rms"] for s in analyzed_segments]
            cent_vals = [s["features_summary"]["frequency_domain"]["spectral_centroid_hz"] for s in analyzed_segments]
            hf_vals = [s["features_summary"]["frequency_domain"]["high_freq_energy_ratio"] for s in analyzed_segments]
            acoustic_summary = {
                "segments_used": len(analyzed_segments),
                "mean_rms": round(float(np.mean(rms_vals)), 6),
                "mean_spectral_centroid_hz": round(float(np.mean(cent_vals)), 2),
                "mean_high_freq_energy_ratio": round(float(np.mean(hf_vals)), 6)
            }
        else:
            acoustic_summary = {"segments_used": 0}

        # Classifier summary only if a trained model actually ran
        pred_segments = [
            s for s in segment_records
            if (s.get("prediction") or {}).get("inference_status") == "success"
        ]
        if model_available and pred_segments:
            spoof_probs = [float(s["prediction"]["probabilities"]["spoof"]) for s in pred_segments]
            bonafide_probs = [float(s["prediction"]["probabilities"]["bonafide"]) for s in pred_segments]
            pred_classes = [int(s["prediction"]["predicted_class_id"]) for s in pred_segments]
            transitions = sum(1 for i in range(1, len(pred_classes)) if pred_classes[i] != pred_classes[i - 1])
            model_summary = {
                "model_predictions_available": True,
                "usable_predictions_count": len(pred_segments),
                "spoof_predicted_segments": sum(1 for c in pred_classes if c == 1),
                "bonafide_predicted_segments": sum(1 for c in pred_classes if c == 0),
                "mean_spoof_score": round(float(np.mean(spoof_probs)), 4),
                "median_spoof_score": round(float(np.median(spoof_probs)), 4),
                "min_spoof_score": round(float(np.min(spoof_probs)), 4),
                "max_spoof_score": round(float(np.max(spoof_probs)), 4),
                "std_spoof_score": round(float(np.std(spoof_probs)), 4),
                "mean_bonafide_score": round(float(np.mean(bonafide_probs)), 4),
                "prediction_transitions": transitions
            }
        else:
            model_summary = {
                "model_predictions_available": False,
                "usable_predictions_count": 0,
                "note": "No trained audio deepfake checkpoint loaded; synthetic speech classification unavailable."
            }

        return {
            "duration_seconds": metadata.get("duration_seconds"),
            "overall_signal_quality": quality_overall.get("status"),
            "total_segments": total_segments,
            "analyzed_segments": len(analyzed_segments),
            "skipped_segments": len(skipped_segments),
            "failed_segments": len(failed_segments),
            "spectral_observations_count": len(artifact_results.get("spectral_observations", [])),
            "total_artifacts_count": len(artifact_results.get("artifacts", [])),
            "acoustic_summary": acoustic_summary,
            "model_prediction_summary": model_summary,
            "interpretation_note": (
                "Average segment scores are descriptive summaries, not calibrated recording-level "
                "probabilities or definitive proof of synthetic speech."
            )
        }
