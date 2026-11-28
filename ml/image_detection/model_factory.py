"""
TRUTHNET Model Factory & Architecture Registry
Provides centralized instantiation of forensic classifiers without coupling the training engine
to any specific network architecture.
"""

from typing import Dict, Type, Any, List
import torch.nn as nn
from ml.image_detection.efficientnet_classifier import EfficientNetB0Classifier

class ModelRegistryError(Exception):
    """Raised when an unregistered or invalid model architecture is requested."""
    pass


class ModelFactory:
    """Registry pattern factory for constructing forensic neural network architectures."""

    _registry: Dict[str, Type[nn.Module]] = {}

    @classmethod
    def register(cls, model_name: str, model_cls: Type[nn.Module]):
        """Registers a model class under a unique identifier."""
        cls._registry[model_name.lower()] = model_cls

    @classmethod
    def create(cls, model_name: str, **kwargs) -> nn.Module:
        """Instantiates a model architecture from the registry."""
        normalized_name = model_name.lower()
        if normalized_name not in cls._registry:
            available = list(cls._registry.keys())
            raise ModelRegistryError(
                f"Architecture '{model_name}' is not registered. Available architectures: {available}"
            )
        return cls._registry[normalized_name](**kwargs)

    @classmethod
    def list_available_models(cls) -> List[str]:
        """Lists all registered architecture identifiers."""
        return list(cls._registry.keys())


# Register core baseline architecture
ModelFactory.register("efficientnet_b0", EfficientNetB0Classifier)
