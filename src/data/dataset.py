"""Dataset module for OmniInspect-AI.

Enforces zero-data-leakage by strictly ingesting pre-computed split definitions
from `splits/{category}.json`. Supports deterministic illumination shifts
and PyTorch DataLoader interfaces.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Literal

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.shifts.transforms import apply_shift


def verify_split_integrity(split_data: Dict[str, Any]) -> bool:
    """Verify cryptographic SHA-256 integrity hash of a split dictionary.

    Args:
        split_data: Loaded split dictionary from splits/{category}.json.

    Returns:
        True if integrity hash matches, False otherwise.
    """
    recorded_hash = split_data.get("integrity_hash")
    if not recorded_hash:
        return False

    temp = dict(split_data)
    temp.pop("integrity_hash", None)
    expected_hash = hashlib.sha256(json.dumps(temp, sort_keys=True).encode("utf-8")).hexdigest()
    return recorded_hash == expected_hash


class MVTecSplitDataset(Dataset):
    """PyTorch Dataset loading strictly from pre-computed split JSONs.

    Guarantees no data leakage by refusing to construct ad-hoc train/test splits.
    """

    def __init__(
        self,
        category: str,
        split_type: Literal[
            "patchcore_fit",
            "normal_val",
            "yolo_train",
            "val",
            "test",
            "test_known",
            "test_unknown",
            "test_normal",
            "train",  # Alias for patchcore_fit
        ] = "patchcore_fit",
        splits_dir: str = "splits",
        image_size: Tuple[int, int] = (224, 224),
        shift_name: str = "clean",
        shift_config: Optional[Dict[str, Any]] = None,
        verify_hash: bool = True,
    ) -> None:
        """Initialize MVTecSplitDataset.

        Args:
            category: MVTec category (e.g. 'bottle').
            split_type: Partition subset to load.
            splits_dir: Directory where pre-computed splits reside.
            image_size: Target (height, width) for image resize.
            shift_name: Illumination shift scenario ('clean', 'mild_dim', etc.).
            shift_config: Shift parameters dictionary from configs/config.yaml.
            verify_hash: Whether to enforce split cryptographic integrity check.
        """
        self.category = category
        self.split_type = "patchcore_fit" if split_type == "train" else split_type
        self.image_size = image_size
        self.shift_name = shift_name
        self.shift_config = shift_config or {}

        split_file = Path(splits_dir) / f"{category}.json"
        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file '{split_file}' not found. "
                f"Please run 'python scripts/make_splits.py --category {category}' first."
            )

        with open(split_file, "r", encoding="utf-8") as f:
            self.split_data = json.load(f)

        if verify_hash and not verify_split_integrity(self.split_data):
            raise ValueError(f"Integrity check failed for {split_file}! File may have been tampered with.")

        self.samples = self._resolve_samples()

        # Standard ImageNet normalization for pre-trained CNN backbones
        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _resolve_samples(self) -> List[Dict[str, Any]]:
        """Resolve sample list for the selected split partition."""
        samples: List[Dict[str, Any]] = []

        if self.split_type == "patchcore_fit":
            for path in self.split_data.get("patchcore_fit", self.split_data.get("train_normal", [])):
                samples.append({"image_path": path, "label": 0, "defect_type": "good", "novelty": "normal"})

        elif self.split_type == "normal_val":
            for path in self.split_data.get("normal_val", self.split_data.get("val_normal", [])):
                samples.append({"image_path": path, "label": 0, "defect_type": "good", "novelty": "normal"})

        elif self.split_type == "yolo_train":
            for item in self.split_data.get("yolo_train", []):
                samples.append({
                    "image_path": item["image"],
                    "label": 0 if item.get("is_background", False) else 1,
                    "defect_type": item["defect_type"],
                    "novelty": item["novelty"],
                })

        elif self.split_type == "val":
            for item in self.split_data.get("val", []):
                samples.append({
                    "image_path": item["image"],
                    "label": item["label"],
                    "defect_type": item["defect_type"],
                    "novelty": item["novelty"],
                })

        elif self.split_type == "test":
            for item in self.split_data.get("test", []):
                samples.append({
                    "image_path": item["image"],
                    "label": item["label"],
                    "defect_type": item["defect_type"],
                    "novelty": item["novelty"],
                })

        elif self.split_type == "test_known":
            for item in self.split_data.get("test", []):
                if item["novelty"] == "known":
                    samples.append({
                        "image_path": item["image"],
                        "label": 1,
                        "defect_type": item["defect_type"],
                        "novelty": "known",
                    })

        elif self.split_type == "test_unknown":
            for item in self.split_data.get("test", []):
                if item["novelty"] == "unknown":
                    samples.append({
                        "image_path": item["image"],
                        "label": 1,
                        "defect_type": item["defect_type"],
                        "novelty": "unknown",
                    })

        elif self.split_type == "test_normal":
            for item in self.split_data.get("test", []):
                if item["novelty"] == "normal":
                    samples.append({
                        "image_path": item["image"],
                        "label": 0,
                        "defect_type": "good",
                        "novelty": "normal",
                    })
        else:
            raise ValueError(f"Unknown split_type: {self.split_type}")

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Fetch item by index with optional illumination shift transform.

        Returns:
            Dict containing:
                - 'image': Normalized PyTorch FloatTensor (3, H, W).
                - 'raw_image': uint8 NumPy RGB array (H, W, 3).
                - 'label': int (0 for normal, 1 for defective).
                - 'defect_type': str name of defect or 'good'.
                - 'novelty': str ('normal', 'known', or 'unknown').
                - 'image_path': str path to source image.
                - 'shift_name': str illumination scenario applied.
        """
        sample = self.samples[idx]
        img_path = sample["image_path"]

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found at path: {img_path}")

        # Read image using OpenCV (BGR -> RGB)
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to load image from {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Resize to standardized image size
        resized = cv2.resize(rgb, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)

        # Apply illumination shift if requested
        if self.shift_name != "clean" and self.shift_name in self.shift_config:
            shifted = apply_shift(resized, self.shift_config[self.shift_name])
        else:
            shifted = resized

        tensor_img = self.tensor_transform(shifted)

        return {
            "image": tensor_img,
            "raw_image": shifted,
            "label": sample["label"],
            "defect_type": sample["defect_type"],
            "novelty": sample["novelty"],
            "image_path": img_path,
            "shift_name": self.shift_name,
        }
