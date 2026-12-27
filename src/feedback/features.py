"""Per-quadrant feature extraction and mutual-information selection for heatmap feedback.

Features per quadrant Q(row, col) on a grid_size x grid_size grid (default 4x4):
1. ResNet-18 avgpool embedding (512-dim) of the RGB image quadrant,
   strictly reusing the PatchCore branch's loaded ResNet-18 backbone.
2. ResNet-18 avgpool embedding (512-dim) of the heatmap quadrant (Jet RGB).
3. grid_size * grid_size (16) one-hot neighborhood features marking 4-connected
   adjacent quadrants.

During training, selects the top K = max(1, floor(sqrt(N))) features by mutual
information where N is the number of training instances.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from sklearn.feature_selection import mutual_info_classif

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def split_into_quadrant_boxes(height: int, width: int, grid_size: int = 4) -> List[Tuple[int, int, int, int]]:
    """Return (y1, y2, x1, x2) pixel bounds for all grid_size^2 quadrants in row-major order."""
    if grid_size < 1:
        raise ValueError(f"grid_size must be >= 1, got {grid_size}")
    y_edges = np.linspace(0, height, grid_size + 1, dtype=int)
    x_edges = np.linspace(0, width, grid_size + 1, dtype=int)
    boxes: List[Tuple[int, int, int, int]] = []
    for r in range(grid_size):
        for c in range(grid_size):
            boxes.append((int(y_edges[r]), int(y_edges[r + 1]), int(x_edges[c]), int(x_edges[c + 1])))
    return boxes


def build_neighborhood_features(grid_size: int = 4) -> np.ndarray:
    """Build (G^2, G^2) binary matrix marking 4-connected adjacent quadrants."""
    n_q = grid_size * grid_size
    mat = np.zeros((n_q, n_q), dtype=np.float32)
    for r in range(grid_size):
        for c in range(grid_size):
            idx = r * grid_size + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    mat[idx, nr * grid_size + nc] = 1.0
    return mat


def heatmap_to_rgb(anomaly_map: np.ndarray) -> np.ndarray:
    """Convert a 2D float anomaly map into an RGB uint8 JET visualization."""
    amap = np.asarray(anomaly_map, dtype=np.float32)
    lo = float(np.min(amap))
    hi = float(np.max(amap))
    norm = (amap - lo) / max(1e-6, hi - lo)
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class FeedbackFeatureExtractor:
    """Extracts per-quadrant ResNet-18 avgpool + neighborhood features reusing PatchCore's backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        grid_size: int = 4,
        crop_size: int = 64,
        device: str = "cpu",
    ) -> None:
        """Initialize FeedbackFeatureExtractor.

        Args:
            backbone: Existing ResNet-18 module from `PatchCore.extractor.backbone`.
                      Never loads a second ResNet-18 instance.
            grid_size: Spatial grid dimension (default 4 -> 16 quadrants).
            crop_size: Resize dimension per quadrant crop for fast CPU avgpool inference.
            device: Execution device ('cpu').
        """
        if backbone is None:
            raise ValueError("Must pass the existing PatchCore ResNet-18 backbone instance.")
        self.backbone = backbone
        self.backbone.eval()
        self.grid_size = int(grid_size)
        self.crop_size = int(crop_size)
        self.device = torch.device(device)
        self._neighbor_matrix = build_neighborhood_features(self.grid_size)

    @torch.no_grad()
    def _encode_crops_avgpool(self, crops_rgb: List[np.ndarray]) -> np.ndarray:
        """Compute ResNet-18 avgpool embeddings (N, 512) for a batch of RGB crops."""
        tensors: List[torch.Tensor] = []
        for crop in crops_rgb:
            if crop.size == 0:
                crop = np.zeros((self.crop_size, self.crop_size, 3), dtype=np.uint8)
            resized = cv2.resize(crop, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
            t = TF.normalize(t, mean=_IMAGENET_MEAN, std=_IMAGENET_STD)
            tensors.append(t)

        batch = torch.stack(tensors, dim=0).to(self.device)

        # Forward directly through ResNet layers up to avgpool without triggering fc
        b = self.backbone
        x = b.conv1(batch)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        emb = torch.flatten(x, 1)
        return emb.cpu().numpy().astype(np.float32)

    def extract_image_quadrant_features(
        self,
        image_rgb: np.ndarray,
        anomaly_map: np.ndarray,
    ) -> np.ndarray:
        """Extract features of shape (grid_size^2, 2 * 512 + grid_size^2) for one image."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected RGB image of shape (H, W, 3).")

        h, w = image_rgb.shape[:2]
        amap = np.asarray(anomaly_map, dtype=np.float32)
        if amap.shape != (h, w):
            amap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)

        hmap_rgb = heatmap_to_rgb(amap)
        boxes = split_into_quadrant_boxes(h, w, self.grid_size)

        img_crops = [image_rgb[y1:y2, x1:x2] for (y1, y2, x1, x2) in boxes]
        map_crops = [hmap_rgb[y1:y2, x1:x2] for (y1, y2, x1, x2) in boxes]

        img_emb = self._encode_crops_avgpool(img_crops)   # (G^2, 512)
        map_emb = self._encode_crops_avgpool(map_crops)   # (G^2, 512)
        return np.concatenate([img_emb, map_emb, self._neighbor_matrix], axis=1).astype(np.float32)


def select_features_by_mutual_info(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    k: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select top K = max(1, floor(sqrt(N))) features by mutual information.

    Returns:
        Tuple of `(X_selected, selected_indices, mi_scores)`.
    """
    n_samples, n_features = X.shape
    if k is None:
        k = max(1, int(math.floor(math.sqrt(max(1, n_samples)))))
    k = min(k, n_features)

    mi_scores = mutual_info_classif(X, y, random_state=seed)
    top_idx = np.argsort(mi_scores)[::-1][:k]
    top_idx = np.sort(top_idx)
    return X[:, top_idx], top_idx, mi_scores
