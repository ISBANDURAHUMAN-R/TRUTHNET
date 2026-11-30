import math
import pytest

from ml.multimodal_intelligence.schemas import (
    FeatureMetadata,
    ModalityEvidence,
    MultimodalFeatureBundle,
    sanitize_float,
)


def test_sanitize_float_handles_nan_inf_and_bool():
    assert sanitize_float(float("nan")) is None
    assert sanitize_float(float("inf")) is None
    assert sanitize_float(float("-inf")) is None
    assert sanitize_float(True) is None
    assert sanitize_float("bad") is None
    assert sanitize_float(0.75) == pytest.approx(0.75)


def test_bundle_availability_and_serialization():
    img = ModalityEvidence(
        modality="image",
        availability_state="available",
        model_probabilities={"authentic": 0.8, "manipulated": 0.2},
        forensic_measurements={"faces_detected": 1.0},
        metadata=FeatureMetadata(
            source_module="ml.facial_forensics",
            source_model_version="efficientnet_b0",
            feature_name="image_forensic_evidence",
            feature_dim=1,
            availability_state="available",
            valid=True,
        ),
    )
    vid = ModalityEvidence(modality="video", availability_state="not_provided")
    aud = ModalityEvidence(modality="audio", availability_state="untrained")
    sync = ModalityEvidence(modality="synchronization", availability_state="not_applicable")

    bundle = MultimodalFeatureBundle(sample_id="s1", image=img, video=vid, audio=aud, synchronization=sync)
    assert bundle.available_modalities() == ["image"]
    d = bundle.to_dict()
    assert d["availability"]["audio"] == "untrained"
    assert d["image"]["model_probabilities"]["authentic"] == pytest.approx(0.8)
