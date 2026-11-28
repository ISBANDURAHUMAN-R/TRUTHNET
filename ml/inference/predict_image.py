"""
TRUTHNET Image Forensic Inference Service
Provides production-quality, low-latency deepfake detection on static facial imagery.
Outputs raw logits, normalized class probabilities, and technical audit metadata.

Usage:
  python -m ml.inference.predict_image --checkpoint path/to/best.pt --image path/to/target.jpg
"""

import os
import sys
import time
import argparse
import json
from typing import Dict, Any, List, Union
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from ml.image_detection.model_factory import ModelFactory
from ml.datasets.transforms import get_evaluation_transforms

class InferenceServiceError(Exception):
    """Raised during inference failures, corrupted images, or unreadable checkpoints."""
    pass


class ImageInferenceService:
    """
    Forensic inference engine that loads model weights once and executes
    deterministic evaluation-mode predictions with disabled gradients.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "auto",
        image_size: int = 224
    ):
        self.checkpoint_path = checkpoint_path
        self.image_size = (image_size, image_size)
        self.device = self._resolve_device(device)
        self.transform = get_evaluation_transforms(image_size=self.image_size)

        self.model, self.metadata = self._load_model_from_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_device(self, device_str: str) -> torch.device:
        if device_str == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_str)

    def _load_model_from_checkpoint(self, path: str):
        if not os.path.exists(path):
            raise InferenceServiceError(f"Model checkpoint not found: {path}")

        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as e:
            raise InferenceServiceError(f"Failed to load checkpoint file: {e}")

        arch_config = ckpt.get("model_architecture", {})
        model_name = arch_config.get("model_name", "efficientnet_b0")

        # Instantiate architecture from factory
        model = ModelFactory.create(
            model_name=model_name,
            num_classes=arch_config.get("num_classes", 2),
            dropout_rate=arch_config.get("dropout_rate", 0.3),
            pretrained=False  # Weights are directly restored from checkpoint
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt

    @torch.no_grad()
    def predict_image(self, image_input: Union[str, Image.Image]) -> Dict[str, Any]:
        """
        Executes binary deepfake detection on a single image.
        Returns predicted class, raw logits, calibrated probabilities, and inference duration.
        """
        t0 = time.perf_counter()

        # 1. Load and validate image
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise InferenceServiceError(f"Target image does not exist: {image_input}")
            try:
                with Image.open(image_input) as img:
                    img = ImageOps.exif_transpose(img)
                    rgb_img = img.convert("RGB")
            except Exception as e:
                raise InferenceServiceError(f"Corrupted or invalid image file: {e}")
            source_ref = image_input
        elif isinstance(image_input, Image.Image):
            rgb_img = image_input.convert("RGB")
            source_ref = "PIL.Image"
        else:
            raise InferenceServiceError(f"Unsupported image input type: {type(image_input)}")

        # 2. Transform into normalized model tensor (1, 3, 224, 224)
        tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)

        # 3. Model forward pass
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

        real_prob = float(probs[0].item())
        fake_prob = float(probs[1].item())
        predicted_class_id = int(torch.argmax(probs).item())
        predicted_class_label = "FAKE" if predicted_class_id == 1 else "REAL"

        duration_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "source": source_ref,
            "predicted_class": predicted_class_label,
            "predicted_class_id": predicted_class_id,
            "probabilities": {
                "real": round(real_prob, 4),
                "fake": round(fake_prob, 4)
            },
            "raw_logits": [round(float(l), 4) for l in logits.squeeze(0).tolist()],
            "inference_duration_ms": duration_ms,
            "model_version": self.metadata.get("config", {}).get("model_name", "efficientnet_b0"),
            "checkpoint_epoch": self.metadata.get("epoch", None)
        }

    @torch.no_grad()
    def predict_batch(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """Executes batched predictions for high-throughput evaluation."""
        return [self.predict_image(p) for p in image_paths]


def main():
    parser = argparse.ArgumentParser(description="TRUTHNET Image Forensics Prediction CLI")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt).")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    parser.add_argument("--device", type=str, default="auto", help="Execution device ('auto', 'cpu', 'cuda').")
    args = parser.parse_args()

    try:
        service = ImageInferenceService(checkpoint_path=args.checkpoint, device=args.device)
        result = service.predict_image(args.image)
        print("\n" + "=" * 60)
        print("TRUTHNET IMAGE FORENSIC INFERENCE RESULT")
        print("=" * 60)
        print(json.dumps(result, indent=2))
        print("=" * 60 + "\n")
    except Exception as e:
        print(f"Inference error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
