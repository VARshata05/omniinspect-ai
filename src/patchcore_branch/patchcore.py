"""PatchCore anomaly detection branch for OmniInspect-AI.

Implements the memory-bank based PatchCore algorithm (Roth et al., 2022) optimized for CPU:
- Intermediate multi-layer ResNet feature extraction (layer2 + layer3)
- Local neighborhood aggregation via adaptive average pooling
- Fast Johnson-Lindenstrauss projected greedy coreset subsampling
- Memory bank disk caching for instant reloading
- k-NN anomaly scoring on CPU returning:
    1. anomaly_map: High-resolution spatial heatmap (H, W)
    2. image_score: Max patch anomaly score
    3. global_embedding: Pooled D-dimensional representation
"""

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.features.extractor import PatchFeatureExtractor
from src.utils.artifacts import compute_file_sha256, compute_patchcore_config_hash


class PatchCore:
    """CPU-optimized PatchCore anomaly detection model."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        layers: Optional[List[str]] = None,
        coreset_sampling_ratio: float = 0.10,
        num_neighbors: int = 3,
        pretrained: bool = True,
        device: str = "cpu",
        seed: int = 42,
        cache_dir: Optional[Union[str, Path]] = "results/cache/patchcore",
    ) -> None:
        """Initialize PatchCore detector.

        Args:
            backbone_name: Torchvision backbone ('resnet18' or 'wide_resnet50_2').
            layers: Intermediate feature layers (default: ['layer2', 'layer3']).
            coreset_sampling_ratio: Fraction of nominal patches to retain in memory bank (0.10 = 10%).
            num_neighbors: Number of nearest neighbors for distance weighting.
            pretrained: Load pretrained ImageNet weights.
            device: Execution device ('cpu').
            seed: Deterministic random seed for coreset projection and sampling.
            cache_dir: Directory where fitted memory banks are cached on disk.
        """
        self.backbone_name = backbone_name
        self.layers = layers or ["layer2", "layer3"]
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.num_neighbors = num_neighbors
        self.pretrained = pretrained
        self.device = torch.device(device)
        self.seed = seed
        self.cache_dir = Path(cache_dir) if cache_dir else None

        self.extractor = PatchFeatureExtractor(
            backbone_name=self.backbone_name,
            layers=self.layers,
            pretrained=self.pretrained,
        ).to(self.device)
        self.extractor.eval()

        self.memory_bank: Optional[torch.Tensor] = None
        self.patch_spatial_dim: Optional[Tuple[int, int]] = None
        self.feature_dim: Optional[int] = None
        self.split_hash: Optional[str] = None
        self.model_config_hash: str = compute_patchcore_config_hash(
            backbone_name=self.backbone_name,
            layers=self.layers,
            coreset_sampling_ratio=self.coreset_sampling_ratio,
            num_neighbors=self.num_neighbors,
            seed=self.seed,
            pretrained=self.pretrained,
        )
        self.cache_file_used: Optional[Path] = None

        self.transform = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _preprocess_input(self, image: Union[np.ndarray, Image.Image, torch.Tensor, str, Path]) -> torch.Tensor:
        """Preprocess an input image to standard tensor format (1, 3, 224, 224)."""
        if isinstance(image, (str, Path)):
            pil_img = Image.open(str(image)).convert("RGB")
            return self.transform(pil_img).unsqueeze(0).to(self.device)
        elif isinstance(image, Image.Image):
            return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.ndim == 3 and image.shape[2] == 3:
                # Assume RGB uint8
                pass
            pil_img = Image.fromarray(image)
            return self.transform(pil_img).unsqueeze(0).to(self.device)
        elif isinstance(image, torch.Tensor):
            if image.ndim == 3:
                image = image.unsqueeze(0)
            return image.to(self.device)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def _greedy_coreset_subsampling(
        self,
        features: torch.Tensor,
        sampling_ratio: float,
        proj_dim: int = 64,
    ) -> torch.Tensor:
        """Greedy k-center coreset selection accelerated with Johnson-Lindenstrauss projection.

        Args:
            features: Tensor of shape (N, D) containing all training patch embeddings.
            sampling_ratio: Fraction of patches to select (e.g. 0.10).
            proj_dim: Dimension for random projection distance approximation.

        Returns:
            Coreset memory bank Tensor of shape (M, D).
        """
        torch.manual_seed(self.seed)
        n_samples, d = features.shape
        n_select = max(1, int(round(n_samples * sampling_ratio)))

        if n_select >= n_samples:
            return features.clone()

        # Random projection for fast Euclidean distance updates
        if d > proj_dim:
            proj_matrix = torch.randn(d, proj_dim, device=self.device) / (proj_dim ** 0.5)
            proj_features = torch.matmul(features, proj_matrix)
        else:
            proj_features = features

        # Precompute squared norms for distance expansion ||x - m||^2 = ||x||^2 + ||m||^2 - 2 x*m
        sq_norms = torch.sum(proj_features ** 2, dim=1)

        # Initial point selected uniformly at random
        selected_indices = [torch.randint(0, n_samples, (1,), device=self.device).item()]
        first_pt = proj_features[selected_indices[0] : selected_indices[0] + 1]

        # Minimum squared distance vector initialized to distance from first point
        min_sq_dists = sq_norms + sq_norms[selected_indices[0]] - 2 * torch.matmul(proj_features, first_pt.T).squeeze(1)
        min_sq_dists = torch.clamp(min_sq_dists, min=0.0)

        for _ in range(1, n_select):
            next_idx = torch.argmax(min_sq_dists).item()
            selected_indices.append(next_idx)
            new_pt = proj_features[next_idx : next_idx + 1]
            new_sq_dists = sq_norms + sq_norms[next_idx] - 2 * torch.matmul(proj_features, new_pt.T).squeeze(1)
            min_sq_dists = torch.minimum(min_sq_dists, torch.clamp(new_sq_dists, min=0.0))

        return features[selected_indices].clone()

    def get_model_hash(self) -> str:
        """Return a hash representing both PatchCore configuration and fitted weights/bank."""
        if self.cache_file_used is not None and self.cache_file_used.exists():
            bank_sha = compute_file_sha256(self.cache_file_used)
        elif self.memory_bank is not None:
            mb_bytes = self.memory_bank.detach().cpu().numpy().tobytes()
            bank_sha = hashlib.sha256(mb_bytes).hexdigest()
        else:
            bank_sha = "unfitted"
        return hashlib.sha256(f"{self.model_config_hash}|{bank_sha}".encode("utf-8")).hexdigest()

    def fit(
        self,
        image_paths: List[Union[str, Path]],
        cache_name: Optional[str] = None,
        force_recompute: bool = False,
        split_hash: Optional[str] = None,
    ) -> "PatchCore":
        """Fit PatchCore memory bank strictly on nominal training images (patchcore_fit).

        Args:
            image_paths: List of file paths to normal training images.
            cache_name: Identifier for memory bank cache file.
            force_recompute: If True, bypass existing disk cache and recompute.
            split_hash: Cryptographic split integrity hash embedded/verified in cache.

        Returns:
            Self instance with populated memory_bank.
        """
        self.split_hash = split_hash

        # 1. Attempt cache load if cache_name is provided
        cache_file = None
        if self.cache_dir and cache_name:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self.cache_dir / f"{cache_name}.pt"
            if cache_file.exists() and not force_recompute:
                loaded = self.load_memory_bank(
                    cache_file,
                    expected_split_hash=split_hash,
                    expected_model_config_hash=self.model_config_hash,
                )
                if loaded:
                    return self

        # 2. Extract patch embeddings across all training images
        if not image_paths:
            raise ValueError("image_paths must not be empty.")

        all_patch_list: List[torch.Tensor] = []
        spatial_dim: Optional[Tuple[int, int]] = None

        with torch.no_grad():
            for p in image_paths:
                tensor = self._preprocess_input(p)
                patches, s_dim = self.extractor(tensor)  # (1, N_patches, D)
                all_patch_list.append(patches.squeeze(0).cpu())
                if spatial_dim is None:
                    spatial_dim = s_dim

        all_patches = torch.cat(all_patch_list, dim=0)  # (Total_patches, D)
        self.patch_spatial_dim = spatial_dim
        self.feature_dim = all_patches.shape[-1]

        # 3. Subsample nominal patches using greedy coreset
        self.memory_bank = self._greedy_coreset_subsampling(
            all_patches,
            sampling_ratio=self.coreset_sampling_ratio,
        )

        # 4. Save to cache
        if cache_file:
            self.save_memory_bank(cache_file, split_hash=split_hash)

        return self

    def save_memory_bank(
        self,
        path: Union[str, Path],
        split_hash: Optional[str] = None,
    ) -> None:
        """Persist memory bank and metadata (including split/model hashes) to disk."""
        if self.memory_bank is None:
            raise ValueError("No fitted memory bank to save.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        sh = split_hash if split_hash is not None else self.split_hash
        torch.save(
            {
                "memory_bank": self.memory_bank,
                "backbone_name": self.backbone_name,
                "layers": self.layers,
                "patch_spatial_dim": self.patch_spatial_dim,
                "feature_dim": self.feature_dim,
                "coreset_sampling_ratio": self.coreset_sampling_ratio,
                "num_neighbors": self.num_neighbors,
                "seed": self.seed,
                "pretrained": self.pretrained,
                "split_hash": sh,
                "model_config_hash": self.model_config_hash,
            },
            str(target),
        )
        self.cache_file_used = target

    def load_memory_bank(
        self,
        path: Union[str, Path],
        expected_split_hash: Optional[str] = None,
        expected_model_config_hash: Optional[str] = None,
    ) -> bool:
        """Load memory bank from disk cache, rejecting stale split or model hashes."""
        target = Path(path)
        if not target.exists():
            return False
        checkpoint = torch.load(str(target), map_location=self.device, weights_only=False)

        if expected_split_hash is not None:
            if checkpoint.get("split_hash") != expected_split_hash:
                return False
        if expected_model_config_hash is not None:
            if checkpoint.get("model_config_hash") != expected_model_config_hash:
                return False

        self.memory_bank = checkpoint["memory_bank"].to(self.device)
        self.backbone_name = checkpoint.get("backbone_name", self.backbone_name)
        self.layers = checkpoint.get("layers", self.layers)
        self.patch_spatial_dim = checkpoint.get("patch_spatial_dim", (28, 28))
        self.feature_dim = checkpoint.get("feature_dim", self.memory_bank.shape[-1])
        self.split_hash = checkpoint.get("split_hash", self.split_hash)
        self.cache_file_used = target
        return True

    @torch.no_grad()
    def predict(
        self,
        image: Union[np.ndarray, Image.Image, torch.Tensor, str, Path],
        target_size: Tuple[int, int] = (224, 224),
    ) -> Dict[str, Any]:
        """Inference returning anomaly map, max patch score, and global embedding.

        Args:
            image: Input image (path, numpy array, PIL Image, or Tensor).
            target_size: Resolution (H, W) for anomaly map output.

        Returns:
            Dictionary with keys:
                - 'anomaly_map': np.ndarray of shape (H, W), dtype float32
                - 'image_score': float (max patch anomaly score)
                - 'global_embedding': np.ndarray of shape (D,), dtype float32
        """
        if self.memory_bank is None:
            raise RuntimeError("PatchCore model must be fitted or loaded before predict().")

        tensor = self._preprocess_input(image)
        patch_emb, (hp, wp) = self.extractor(tensor)  # (1, P, D)
        test_patches = patch_emb.squeeze(0)  # (P, D)

        # 1. Global Embedding: spatial average over patch embeddings
        global_embedding = test_patches.mean(dim=0).cpu().numpy().astype(np.float32)

        # 2. Pairwise distances to memory bank on CPU
        # ||p - m||^2 = ||p||^2 + ||m||^2 - 2 p*m
        p_sq = torch.sum(test_patches ** 2, dim=1, keepdim=True)
        m_sq = torch.sum(self.memory_bank ** 2, dim=1, keepdim=True).T
        dists_sq = p_sq + m_sq - 2 * torch.matmul(test_patches, self.memory_bank.T)
        dists_sq = torch.clamp(dists_sq, min=0.0)

        # Nearest neighbor patch anomaly score
        min_dists = torch.sqrt(torch.min(dists_sq, dim=1).values)  # (P,)

        # 3. Image score: max patch anomaly score
        image_score = float(torch.max(min_dists).item())

        # 4. Anomaly Map: interpolate to target_size and apply Gaussian smoothing
        patch_scores_2d = min_dists.reshape(1, 1, hp, wp)
        anomaly_map = F.interpolate(
            patch_scores_2d,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze().cpu().numpy()

        # Gaussian smoothing filter (standard sigma=4 for PatchCore)
        smoothed_map = ndimage.gaussian_filter(anomaly_map, sigma=4.0)

        return {
            "anomaly_map": smoothed_map.astype(np.float32),
            "image_score": image_score,
            "global_embedding": global_embedding,
        }

    def evaluate(
        self,
        test_items: List[Dict[str, Any]],
        compute_pixel: bool = True,
    ) -> Dict[str, float]:
        """Evaluate Image AUROC, Pixel AUROC, and CPU latency on a clean test set.

        Args:
            test_items: List of test dicts containing 'image' and 'label' (0=good, 1=defect).
            compute_pixel: Whether to compute pixel-level AUROC using ground truth masks.

        Returns:
            Dictionary with metrics: 'image_auroc', 'pixel_auroc', 'seconds_per_image'.
        """
        y_true_img: List[int] = []
        y_scores_img: List[float] = []

        y_true_pix: List[int] = []
        y_scores_pix: List[float] = []

        total_inference_time = 0.0

        for item in test_items:
            img_path = Path(item["image"])
            label = int(item["label"])

            t0 = time.perf_counter()
            pred = self.predict(img_path)
            t1 = time.perf_counter()
            total_inference_time += (t1 - t0)

            y_true_img.append(label)
            y_scores_img.append(pred["image_score"])

            if compute_pixel:
                amap = pred["anomaly_map"]
                h, w = amap.shape
                if label == 1:
                    parts = list(img_path.parts)
                    try:
                        idx = parts.index("test")
                        parts[idx] = "ground_truth"
                        parts[-1] = parts[-1].replace(".png", "_mask.png")
                        mask_path = Path(*parts)
                        if mask_path.exists():
                            mask = np.array(Image.open(mask_path).convert("L"))
                            mask = (mask > 0).astype(np.uint8)
                            if mask.shape != (h, w):
                                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                        else:
                            mask = np.zeros((h, w), dtype=np.uint8)
                    except ValueError:
                        mask = np.zeros((h, w), dtype=np.uint8)
                else:
                    mask = np.zeros((h, w), dtype=np.uint8)

                y_true_pix.extend(mask.flatten())
                y_scores_pix.extend(amap.flatten())

        image_auroc = float(roc_auc_score(y_true_img, y_scores_img)) if len(set(y_true_img)) > 1 else 1.0

        pixel_auroc = 0.0
        if compute_pixel and len(set(y_true_pix)) > 1:
            pixel_auroc = float(roc_auc_score(y_true_pix, y_scores_pix))

        seconds_per_image = total_inference_time / max(1, len(test_items))

        return {
            "image_auroc": image_auroc,
            "pixel_auroc": pixel_auroc,
            "seconds_per_image": seconds_per_image,
            "num_test_samples": len(test_items),
        }

