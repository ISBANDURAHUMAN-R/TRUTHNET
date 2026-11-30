"""
TRUTHNET Phase 7 — Modality Registry
Validates modality states, supported input combinations, and availability masks.
"""

from typing import Dict, List, Tuple
from ml.multimodal_intelligence.schemas import MODALITY_STATES, SYNC_STATES


class ModalityRegistryError(ValueError):
    """Raised when an unknown modality, invalid state, or unsupported input combination is given."""


class ModalityRegistry:
    """Central registry for modality availability validation and mask construction."""

    PRIMARY_MODALITIES: Tuple[str, ...] = ("image", "video", "audio")
    ALL_MODALITIES: Tuple[str, ...] = ("image", "video", "audio", "synchronization")

    @classmethod
    def validate_state(cls, modality: str, state: str) -> None:
        if modality not in cls.ALL_MODALITIES:
            raise ModalityRegistryError(f"Unknown modality: '{modality}'")
        valid_states = SYNC_STATES if modality == "synchronization" else MODALITY_STATES
        if state not in valid_states:
            raise ModalityRegistryError(
                f"Invalid state '{state}' for modality '{modality}'. Expected one of {valid_states}."
            )

    @classmethod
    def validate_availability_map(cls, availability: Dict[str, str]) -> Dict[str, str]:
        normalized: Dict[str, str] = {}
        for mod in cls.ALL_MODALITIES:
            default_state = "not_applicable" if mod == "synchronization" else "not_provided"
            state = availability.get(mod, default_state)
            cls.validate_state(mod, state)
            normalized[mod] = state
        return normalized

    @classmethod
    def build_binary_mask(cls, availability: Dict[str, str]) -> Dict[str, float]:
        """Returns 1.0 strictly for 'available' modalities and 0.0 for all other states."""
        normalized = cls.validate_availability_map(availability)
        return {mod: 1.0 if state == "available" else 0.0 for mod, state in normalized.items()}

    @classmethod
    def describe_input_mode(cls, availability: Dict[str, str]) -> str:
        normalized = cls.validate_availability_map(availability)
        has_img = normalized["image"] == "available"
        has_vid = normalized["video"] == "available"
        has_aud = normalized["audio"] == "available"
        has_sync = normalized["synchronization"] == "available"

        if has_vid and has_aud and has_sync:
            return "complete_av"
        if has_vid and has_aud:
            return "video_and_audio"
        if has_img and has_aud:
            return "image_and_audio"
        if has_vid:
            return "video_only"
        if has_img:
            return "image_only"
        if has_aud:
            return "audio_only"
        return "no_available_modalities"

    @classmethod
    def has_any_usable_modality(cls, availability: Dict[str, str]) -> bool:
        normalized = cls.validate_availability_map(availability)
        return any(normalized[m] == "available" for m in cls.ALL_MODALITIES)
