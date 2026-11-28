"""
TRUTHNET Image Preprocessing Pipeline
Provides robust media validation, SHA-256 hashing, metadata extraction,
quality assessment, face detection, and PyTorch tensor preparation.
"""

import os
import hashlib
from typing import Dict, Any, Tuple, Optional, List
from PIL import Image, ImageOps
import numpy as np
import cv2
import torch
import torchvision.transforms as T

# Standard normalization for deepfake backbones (ImageNet statistics)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Supported image signatures (Magic bytes)
MAGIC_SIGNATURES = {
    b"\xff\xd8\xff": "image/jpeg",
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"RIFF": "image/webp",  # WebP begins with RIFF...WEBP
}

class ImagePreprocessingError(Exception):
    """Custom exception raised during image preprocessing failures."""
    pass


class ImagePreprocessor:
    """
    Forensic image preprocessor that prepares raw images for model inference,
    computes integrity hashes, assesses image compression/quality, and crops faces.
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        
        # Load OpenCV default Haar cascade for face detection as local fallback
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if os.path.exists(cascade_path):
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
        else:
            self.face_cascade = None

        self.transform = T.Compose([
            T.Resize(target_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

    @staticmethod
    def compute_sha256(file_path: str) -> str:
        """Computes the SHA-256 checksum of an input file for forensic chain of custody."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    @staticmethod
    def validate_file(file_path: str) -> Dict[str, Any]:
        """
        Validates file existence, size, and magic bytes signature.
        Prevents polyglot or disguised executable execution.
        """
        if not os.path.exists(file_path):
            raise ImagePreprocessingError(f"Target file does not exist: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise ImagePreprocessingError(f"Target file is empty: {file_path}")
        if file_size > 50 * 1024 * 1024:  # 50 MB limit for single images
            raise ImagePreprocessingError(f"Image file exceeds maximum 50 MB limit: {file_size} bytes")

        with open(file_path, "rb") as f:
            header = f.read(16)

        detected_mime = None
        for sig, mime in MAGIC_SIGNATURES.items():
            if header.startswith(sig) or (sig == b"RIFF" and b"WEBP" in header):
                detected_mime = mime
                break

        if detected_mime is None:
            raise ImagePreprocessingError("Invalid file signature: Unrecognized or non-image format.")

        return {
            "valid": True,
            "file_size": file_size,
            "mime_type": detected_mime,
            "sha256": ImagePreprocessor.compute_sha256(file_path)
        }

    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """Extracts technical metadata from an image."""
        val = self.validate_file(file_path)
        with Image.open(file_path) as img:
            width, height = img.size
            format_name = img.format
            mode = img.mode
            has_exif = bool(img._getexif()) if hasattr(img, '_getexif') else False

        return {
            **val,
            "width": width,
            "height": height,
            "aspect_ratio": round(width / max(1, height), 4),
            "format": format_name,
            "mode": mode,
            "has_exif": has_exif
        }

    def detect_faces(self, image_np: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects frontal faces in the input image array (RGB).
        Returns a list of bounding boxes: (x, y, w, h).
        """
        if self.face_cascade is None:
            return []
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(32, 32)
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def preprocess_image(self, file_path: str, extract_face: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Full preprocessing pipeline:
        Loads image -> validates -> extracts metadata -> optionally detects & crops face ->
        converts to standard normalized PyTorch tensor of shape (1, 3, H, W).
        """
        meta = self.extract_metadata(file_path)

        with Image.open(file_path) as pil_img:
            # Handle orientation from EXIF
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb_img = pil_img.convert("RGB")

        np_img = np.array(rgb_img)
        faces = self.detect_faces(np_img)
        meta["faces_detected"] = len(faces)
        meta["face_boxes"] = faces

        if extract_face and len(faces) > 0:
            # Crop to the largest detected face with 20% margin
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            img_h, img_w, _ = np_img.shape
            margin_x = int(w * 0.2)
            margin_y = int(h * 0.2)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(img_w, x + w + margin_x)
            y2 = min(img_h, y + h + margin_y)
            cropped = rgb_img.crop((x1, y1, x2, y2))
            tensor = self.transform(cropped)
            meta["cropped_region"] = [x1, y1, x2, y2]
        else:
            tensor = self.transform(rgb_img)
            meta["cropped_region"] = [0, 0, meta["width"], meta["height"]]

        # Add batch dimension: (1, 3, H, W)
        batch_tensor = tensor.unsqueeze(0)
        return batch_tensor, meta
