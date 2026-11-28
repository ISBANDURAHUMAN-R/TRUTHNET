"""
TRUTHNET Phase 5 — Audio Model Factory
"""

from typing import Dict, Type, List
import torch.nn as nn
from ml.audio_forensics.audio_classifier import LogMelAudioCNN


class AudioModelFactory:
    _registry: Dict[str, Type[nn.Module]] = {
        "logmel_cnn": LogMelAudioCNN
    }

    @classmethod
    def register(cls, name: str, model_cls: Type[nn.Module]):
        cls._registry[name.lower()] = model_cls

    @classmethod
    def create(cls, name: str, **kwargs) -> nn.Module:
        key = name.lower()
        if key not in cls._registry:
            raise ValueError(f"Unknown audio model '{name}'. Available: {list(cls._registry.keys())}")
        return cls._registry[key](**kwargs)

    @classmethod
    def list_models(cls) -> List[str]:
        return list(cls._registry.keys())
