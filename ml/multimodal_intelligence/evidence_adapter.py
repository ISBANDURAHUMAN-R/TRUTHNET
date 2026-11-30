"""
TRUTHNET Phase 7 — Evidence Adapter
Consumes actual outputs and JSON reports from Phases 2, 3, 4, 5A/5B, and 6
without modifying previous phases or fabricating missing/untrained outputs.
"""

from typing import Dict, Any, Optional, List
import uuid

from ml.multimodal_intelligence.schemas import (
    FeatureMetadata,
    ModalityEvidence,
    MultimodalFeatureBundle,
    sanitize_float,
)


class EvidenceAdapter:
    """
    Converts Phase 2–6 outputs into traceable ModalityEvidence objects.
    Strictly separates neural model predictions from signal-processing measurements.
    """

    @staticmethod
    def from_image_and_facial_outputs(
        image_classifier_output: Optional[Dict[str, Any]] = None,
        phase3_report: Optional[Dict[str, Any]] = None,
    ) -> ModalityEvidence:
        if image_classifier_output is None and phase3_report is None:
            return ModalityEvidence(
                modality="image",
                availability_state="not_provided",
                metadata=FeatureMetadata(
                    source_module="ml.inference.predict_image / ml.facial_forensics",
                    source_model_version=None,
                    feature_name="image_forensic_evidence",
                    feature_dim=0,
                    availability_state="not_provided",
                    valid=False,
                    reason="No image classifier output or Phase 3 report provided.",
                ),
            )

        clf_out = image_classifier_output
        if clf_out is None and phase3_report is not None:
            clf_out = phase3_report.get("classifier_output")

        analysis_status = (phase3_report or {}).get("analysis_status")
        if analysis_status in ("failed", "error"):
            return ModalityEvidence(
                modality="image",
                availability_state="failed",
                metadata=FeatureMetadata(
                    source_module="ml.facial_forensics",
                    source_model_version=None,
                    feature_name="image_forensic_evidence",
                    feature_dim=0,
                    availability_state="failed",
                    valid=False,
                    reason=f"Phase 3 analysis failed: {analysis_status}",
                ),
            )

        probs = None
        logits = None
        model_version = None
        model_trained = False

        if isinstance(clf_out, dict):
            raw_probs = clf_out.get("probabilities")
            if isinstance(raw_probs, dict) and raw_probs:
                p_real = sanitize_float(raw_probs.get("REAL", raw_probs.get("real")))
                p_fake = sanitize_float(raw_probs.get("FAKE", raw_probs.get("fake")))
                if p_real is not None and p_fake is not None:
                    probs = {"authentic": p_real, "manipulated": p_fake}
                    model_trained = True

            raw_logits = clf_out.get("raw_logits")
            if isinstance(raw_logits, list) and len(raw_logits) == 2:
                l0, l1 = sanitize_float(raw_logits[0]), sanitize_float(raw_logits[1])
                if l0 is not None and l1 is not None:
                    logits = [l0, l1]

            model_version = clf_out.get("model_version") or clf_out.get("checkpoint_sha256")

        artifact_metrics = (phase3_report or {}).get("artifact_metrics", {}) or {}
        quality_assessment = (phase3_report or {}).get("quality_assessment", {}) or {}

        forensic_measurements: Dict[str, Optional[float]] = {
            "faces_detected": sanitize_float((phase3_report or {}).get("faces_detected")),
            "boundary_discontinuity_score": sanitize_float(
                (artifact_metrics.get("boundary") or {}).get("boundary_discontinuity_score")
            ),
            "high_frequency_ratio": sanitize_float(
                (artifact_metrics.get("frequency") or {}).get("high_frequency_ratio")
            ),
            "texture_disparity": sanitize_float(
                (artifact_metrics.get("texture") or {}).get("face_background_texture_ratio")
            ),
        }

        quality_measurements: Dict[str, Optional[float]] = {
            "blur_laplacian_var": sanitize_float(quality_assessment.get("blur_score")),
            "brightness_mean": sanitize_float(quality_assessment.get("brightness")),
            "quality_score": sanitize_float(quality_assessment.get("overall_quality_score")),
        }

        has_forensic = any(v is not None for v in forensic_measurements.values())
        if model_trained or has_forensic:
            state = "available" if (model_trained or phase3_report is not None) else "untrained"
        elif clf_out is not None and not model_trained:
            state = "untrained"
        else:
            state = "unavailable"

        return ModalityEvidence(
            modality="image",
            availability_state=state,
            model_logits=logits,
            model_probabilities=probs,
            forensic_measurements=forensic_measurements,
            quality_measurements=quality_measurements,
            metadata=FeatureMetadata(
                source_module="ml.inference.predict_image+ml.facial_forensics",
                source_model_version=model_version,
                feature_name="image_forensic_evidence",
                feature_dim=len(forensic_measurements),
                availability_state=state,
                valid=(state == "available"),
                provenance={
                    "image_sha256": ((phase3_report or {}).get("input") or {}).get("image_sha256"),
                    "phase3_analysis_id": (phase3_report or {}).get("analysis_id"),
                },
            ),
        )

    @staticmethod
    def from_video_report(phase4_report: Optional[Dict[str, Any]]) -> ModalityEvidence:
        if phase4_report is None:
            return ModalityEvidence(
                modality="video",
                availability_state="not_provided",
                metadata=FeatureMetadata(
                    source_module="ml.video_forensics",
                    source_model_version=None,
                    feature_name="video_temporal_evidence",
                    feature_dim=0,
                    availability_state="not_provided",
                    valid=False,
                    reason="No Phase 4 video forensic report provided.",
                ),
            )

        status = (phase4_report.get("analysis") or {}).get("status", "unknown")
        if status in ("failed", "error"):
            return ModalityEvidence(
                modality="video",
                availability_state="failed",
                metadata=FeatureMetadata(
                    source_module="ml.video_forensics",
                    source_model_version=None,
                    feature_name="video_temporal_evidence",
                    feature_dim=0,
                    availability_state="failed",
                    valid=False,
                    reason=f"Phase 4 analysis failed: {status}",
                ),
            )

        frames: List[Dict[str, Any]] = phase4_report.get("frames", []) or []
        temporal = phase4_report.get("temporal_analysis", {}) or {}
        summary = phase4_report.get("evidence_summary", {}) or {}
        models = phase4_report.get("models", []) or []
        anomalies = phase4_report.get("anomalies", []) or []

        analyzed_count = int(summary.get("analyzed_frames_count", 0) or 0)
        if analyzed_count == 0 and len(frames) == 0:
            return ModalityEvidence(
                modality="video",
                availability_state="unavailable",
                metadata=FeatureMetadata(
                    source_module="ml.video_forensics",
                    source_model_version=None,
                    feature_name="video_temporal_evidence",
                    feature_dim=0,
                    availability_state="unavailable",
                    valid=False,
                    reason="No analyzed video frames available.",
                ),
            )

        temporal_seq: List[List[float]] = []
        timestamps: List[float] = []
        valid_mask: List[bool] = []
        fake_probs: List[float] = []

        for idx, fr in enumerate(frames):
            ts = sanitize_float(fr.get("timestamp_seconds"))
            if ts is None:
                ts = float(idx)
            p_fake = sanitize_float((fr.get("probabilities") or {}).get("FAKE"))
            q_score = sanitize_float((fr.get("quality") or {}).get("blur_score"))
            face_det = 1.0 if fr.get("face_detected") else 0.0
            is_valid = fr.get("status") == "analyzed"

            if p_fake is not None:
                fake_probs.append(p_fake)

            temporal_seq.append([
                p_fake if p_fake is not None else 0.0,
                q_score if q_score is not None else 0.0,
                face_det,
                1.0 if is_valid else 0.0,
            ])
            timestamps.append(ts)
            valid_mask.append(bool(is_valid))

        probs = None
        if fake_probs:
            mean_fake = sum(fake_probs) / len(fake_probs)
            probs = {"authentic": 1.0 - mean_fake, "manipulated": mean_fake}

        forensic_measurements: Dict[str, Optional[float]] = {
            "analyzed_frames_count": sanitize_float(summary.get("analyzed_frames_count")),
            "anomaly_count": sanitize_float(len(anomalies)),
            "mean_fake_probability": sanitize_float(summary.get("mean_fake_probability")),
            "std_fake_probability": sanitize_float(temporal.get("probability_std")),
            "max_frame_delta": sanitize_float(temporal.get("max_consecutive_delta")),
            "face_track_count": sanitize_float(len(phase4_report.get("face_tracks", []) or [])),
        }
        quality_measurements: Dict[str, Optional[float]] = {
            "skipped_frame_ratio": sanitize_float(
                (summary.get("skipped_frames_count", 0) or 0) / max(1, len(frames))
            ),
            "duration_seconds": sanitize_float((phase4_report.get("video") or {}).get("duration_seconds")),
        }

        model_ver = models[0].get("model_name") if models and isinstance(models[0], dict) else None
        return ModalityEvidence(
            modality="video",
            availability_state="available",
            model_probabilities=probs,
            forensic_measurements=forensic_measurements,
            quality_measurements=quality_measurements,
            temporal_sequence=temporal_seq,
            temporal_timestamps=timestamps,
            temporal_mask=valid_mask,
            metadata=FeatureMetadata(
                source_module="ml.video_forensics",
                source_model_version=model_ver,
                feature_name="video_temporal_evidence",
                feature_dim=len(forensic_measurements),
                availability_state="available",
                valid=True,
                provenance={
                    "video_sha256": (phase4_report.get("video") or {}).get("sha256"),
                    "phase4_analysis_id": phase4_report.get("analysis_id"),
                },
            ),
        )

    @staticmethod
    def from_audio_report(phase5_report: Optional[Dict[str, Any]]) -> ModalityEvidence:
        if phase5_report is None:
            return ModalityEvidence(
                modality="audio",
                availability_state="not_provided",
                metadata=FeatureMetadata(
                    source_module="ml.audio_forensics",
                    source_model_version=None,
                    feature_name="audio_forensic_evidence",
                    feature_dim=0,
                    availability_state="not_provided",
                    valid=False,
                    reason="No Phase 5 audio forensic report provided.",
                ),
            )

        status = (phase5_report.get("analysis") or {}).get("status", "unknown")
        if status in ("failed", "error"):
            return ModalityEvidence(
                modality="audio",
                availability_state="failed",
                metadata=FeatureMetadata(
                    source_module="ml.audio_forensics",
                    source_model_version=None,
                    feature_name="audio_forensic_evidence",
                    feature_dim=0,
                    availability_state="failed",
                    valid=False,
                    reason=f"Phase 5 analysis failed: {status}",
                ),
            )

        segments = phase5_report.get("segments", []) or []
        acoustic = phase5_report.get("acoustic_features", {}) or {}
        quality = phase5_report.get("quality_assessment", {}) or {}
        summary = phase5_report.get("evidence_summary", {}) or {}
        artifacts = phase5_report.get("artifacts", []) or []
        models = phase5_report.get("models", []) or []

        spoof_probs: List[float] = []
        any_untrained = False
        for seg in segments:
            inf = seg.get("model_inference") or {}
            if inf.get("inference_status") == "unavailable_untrained_model":
                any_untrained = True
            p_map = inf.get("probabilities")
            if isinstance(p_map, dict) and "spoof" in p_map:
                sp = sanitize_float(p_map["spoof"])
                if sp is not None:
                    spoof_probs.append(sp)

        probs = None
        if spoof_probs:
            mean_spoof = sum(spoof_probs) / len(spoof_probs)
            probs = {"authentic": 1.0 - mean_spoof, "manipulated": mean_spoof}

        forensic_measurements: Dict[str, Optional[float]] = {
            "analyzed_segments": sanitize_float(summary.get("analyzed_segments")),
            "artifact_count": sanitize_float(len(artifacts)),
            "spectral_centroid_mean": sanitize_float(acoustic.get("spectral_centroid_mean")),
            "spectral_rolloff_mean": sanitize_float(acoustic.get("spectral_rolloff_mean")),
            "zero_crossing_rate_mean": sanitize_float(acoustic.get("zcr_mean")),
            "hf_energy_ratio": sanitize_float(acoustic.get("hf_energy_ratio")),
        }
        quality_measurements: Dict[str, Optional[float]] = {
            "rms_mean": sanitize_float(quality.get("rms_mean")),
            "silence_ratio": sanitize_float(quality.get("silence_ratio")),
            "clipping_ratio": sanitize_float(quality.get("clipping_ratio")),
            "snr_estimate_db": sanitize_float(quality.get("snr_estimate_db")),
        }

        has_acoustic = any(v is not None for v in forensic_measurements.values())
        if probs is not None or has_acoustic:
            state = "available"
        elif any_untrained:
            state = "untrained"
        else:
            state = "unavailable"

        model_ver = models[0].get("model_version") if models and isinstance(models[0], dict) else None
        return ModalityEvidence(
            modality="audio",
            availability_state=state,
            model_probabilities=probs,
            forensic_measurements=forensic_measurements,
            quality_measurements=quality_measurements,
            metadata=FeatureMetadata(
                source_module="ml.audio_forensics",
                source_model_version=model_ver,
                feature_name="audio_forensic_evidence",
                feature_dim=len(forensic_measurements),
                availability_state=state,
                valid=(state == "available"),
                reason="Untrained audio classifier; acoustic features only." if (any_untrained and probs is None) else None,
                provenance={
                    "audio_sha256": (phase5_report.get("audio") or {}).get("sha256"),
                    "phase5_analysis_id": phase5_report.get("analysis_id"),
                    "classifier_trained": probs is not None,
                },
            ),
        )

    @staticmethod
    def from_av_sync_report(phase6_report: Optional[Dict[str, Any]]) -> ModalityEvidence:
        if phase6_report is None:
            return ModalityEvidence(
                modality="synchronization",
                availability_state="not_applicable",
                metadata=FeatureMetadata(
                    source_module="ml.av_forensics",
                    source_model_version=None,
                    feature_name="av_synchronization_evidence",
                    feature_dim=0,
                    availability_state="not_applicable",
                    valid=False,
                    reason="No Phase 6 audio-video synchronization report provided.",
                ),
            )

        fusion = phase6_report.get("evidence_fusion", {}) or {}
        track_analyses = phase6_report.get("track_synchronization", []) or []
        cross_modal = phase6_report.get("cross_modal_evidence", []) or []
        status = phase6_report.get("analysis_status", "unknown")

        if status in ("mouth_landmarks_unavailable", "unavailable") or len(track_analyses) == 0:
            return ModalityEvidence(
                modality="synchronization",
                availability_state="unavailable",
                forensic_measurements={
                    "track_count": 0.0,
                    "cross_modal_evidence_count": sanitize_float(len(cross_modal)),
                },
                metadata=FeatureMetadata(
                    source_module="ml.av_forensics",
                    source_model_version=None,
                    feature_name="av_synchronization_evidence",
                    feature_dim=2,
                    availability_state="unavailable",
                    valid=False,
                    reason=f"Synchronization unavailable: {status}",
                    provenance={"phase6_report_id": phase6_report.get("report_id")},
                ),
            )

        best_track = track_analyses[0]
        global_sync = best_track.get("global_synchronization", {}) or {}
        forensic_measurements: Dict[str, Optional[float]] = {
            "peak_correlation": sanitize_float(global_sync.get("peak_correlation")),
            "estimated_offset_seconds": sanitize_float(global_sync.get("estimated_offset_seconds")),
            "abs_offset_seconds": sanitize_float(
                abs(global_sync["estimated_offset_seconds"])
                if sanitize_float(global_sync.get("estimated_offset_seconds")) is not None
                else None
            ),
            "speech_activity_ratio": sanitize_float((phase6_report.get("speech_activity") or {}).get("speech_ratio")),
            "track_count": sanitize_float(len(track_analyses)),
            "cross_modal_evidence_count": sanitize_float(len(cross_modal)),
        }

        return ModalityEvidence(
            modality="synchronization",
            availability_state="available",
            forensic_measurements=forensic_measurements,
            quality_measurements={
                "fusion_confidence": sanitize_float(fusion.get("confidence")),
            },
            metadata=FeatureMetadata(
                source_module="ml.av_forensics",
                source_model_version=phase6_report.get("landmark_backend"),
                feature_name="av_synchronization_evidence",
                feature_dim=len(forensic_measurements),
                availability_state="available",
                valid=True,
                provenance={"phase6_report_id": phase6_report.get("report_id")},
            ),
        )

    @classmethod
    def build_bundle(
        cls,
        sample_id: Optional[str] = None,
        image_classifier_output: Optional[Dict[str, Any]] = None,
        phase3_report: Optional[Dict[str, Any]] = None,
        phase4_report: Optional[Dict[str, Any]] = None,
        phase5_report: Optional[Dict[str, Any]] = None,
        phase6_report: Optional[Dict[str, Any]] = None,
    ) -> MultimodalFeatureBundle:
        sid = sample_id or str(uuid.uuid4())
        img_ev = cls.from_image_and_facial_outputs(image_classifier_output, phase3_report)
        vid_ev = cls.from_video_report(phase4_report)
        aud_ev = cls.from_audio_report(phase5_report)
        sync_ev = cls.from_av_sync_report(phase6_report)

        warnings: List[str] = []
        for ev in (img_ev, vid_ev, aud_ev, sync_ev):
            if ev.metadata and ev.metadata.reason and ev.availability_state != "not_provided":
                warnings.append(f"{ev.modality}: {ev.metadata.reason}")

        return MultimodalFeatureBundle(
            sample_id=sid,
            image=img_ev,
            video=vid_ev,
            audio=aud_ev,
            synchronization=sync_ev,
            provenance={"adapter_version": "1.0"},
            warnings=warnings,
        )
