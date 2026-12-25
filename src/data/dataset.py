"""Dataset module for OmniInspect-AI.

Enforces zero-data-leakage by strictly ingesting pre-computed split definitions
from `splits/{category}_seed{seed}.json`. Supports deterministic illumination shifts
and PyTorch DataLoader interfaces.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.shifts.transforms import apply_shift
from src.utils.artifacts import load_split_with_hash, verify_split_integrity


class MVTecSplitDataset(Dataset):
    """PyTorch Dataset loading strictly from pre-computed per-(category, seed) split JSONs.

    Guarantees no data leakage by refusing to construct ad-hoc train/test splits.
    """

    def __init__(
        self,
        category: str,
        split_type: Literal[
            "calib",
            "feedback",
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
        seed: int = 42,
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
            seed: Deterministic split seed (e.g. 42, 123, 456).
            splits_dir: Directory where pre-computed splits reside.
            image_size: Target (height, width) for image resize.
            shift_name: Illumination shift scenario ('clean', 'mild_dim', etc.).
            shift_config: Shift parameters dictionary from configs/config.yaml.
            verify_hash: Whether to enforce split cryptographic integrity check.
        """
        self.category = category
        self.seed = int(seed)
        self.split_type = "patchcore_fit" if split_type == "train" else split_type
        self.image_size = image_size
        self.shift_name = shift_name
        self.shift_config = shift_config or {}

        self.split_data, self.split_hash = load_split_with_hash(
            category=category,
            seed=self.seed,
            splits_dir=splits_dir,
            verify_hash=verify_hash,
        )

        self.samples = self._resolve_samples()

        self.tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _resolve_samples(self) -> List[Dict[str, Any]]:
        """Resolve sample list for the selected split partition."""
        samples: List[Dict[str, Any]] = []

        if self.split_type in ("calib", "feedback", "patchcore_fit", "normal_val"):
            fallback_key = "train_normal" if self.split_type == "patchcore_fit" else (
                "val_normal" if self.split_type == "normal_val" else self.split_type
            )
            paths = self.split_data.get(self.split_type, self.split_data.get(fallback_key, []))
            for path in paths:
                samples.append({"image_path": path, "label": 0, "defect_type": "good", "novelty": "normal"})

        elif self.split_type == "yolo_train":
            for item in self.split_data.get("yolo_train", []):
                samples.append({
                    "image_path": item["image"],
                    "label": 0 if item.get("is_background", False) else 1,
                    "defect_type": item["defect_type"],
                    "novelty": item["novelty"],
                })

        elif self.split_type in ("val", "test"):
            for item in self.split_data.get(self.split_type, []):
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
        """Fetch item by index with optional illumination shift transform."""
        sample = self.samples[idx]
        img_path = sample["image_path"]

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found at path: {img_path}")

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to load image from {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(rgb, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)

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


__all__ = ["MVTecSplitDataset", "verify_split_integrity"]
