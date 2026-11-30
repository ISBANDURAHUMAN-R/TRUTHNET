import pytest

from ml.multimodal_intelligence.modality_registry import ModalityRegistry, ModalityRegistryError


def test_modality_registry_masks_and_modes():
    avail = {
        "image": "not_provided",
        "video": "available",
        "audio": "available",
        "synchronization": "available",
    }
    mask = ModalityRegistry.build_binary_mask(avail)
    assert mask == {"image": 0.0, "video": 1.0, "audio": 1.0, "synchronization": 1.0}
    assert ModalityRegistry.describe_input_mode(avail) == "complete_av"
    assert ModalityRegistry.has_any_usable_modality(avail) is True


def test_modality_registry_rejects_invalid_states():
    with pytest.raises(ModalityRegistryError):
        ModalityRegistry.validate_state("image", "not_applicable")
    with pytest.raises(ModalityRegistryError):
        ModalityRegistry.validate_state("synchronization", "untrained")
    with pytest.raises(ModalityRegistryError):
        ModalityRegistry.validate_state("unknown_mod", "available")


def test_modality_registry_untrained_does_not_enable_mask():
    avail = {"image": "untrained", "video": "failed", "audio": "unavailable", "synchronization": "not_applicable"}
    mask = ModalityRegistry.build_binary_mask(avail)
    assert all(v == 0.0 for v in mask.values())
    assert ModalityRegistry.has_any_usable_modality(avail) is False
