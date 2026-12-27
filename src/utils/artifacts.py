"""Centralized artifact path resolution and cache-key hashing for OmniInspect-AI.

Ensures every split, YOLO dataset, weight checkpoint, PatchCore memory bank,
feature table, and evaluation result is isolated per (category, seed), and that
caches embed both the cryptographic split hash and model hash so stale caches
are never reused after splits or models change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


def get_category_seed_tag(category: str, seed: int) -> str:
    """Return canonical '{category}_seed{seed}' identifier."""
    return f"{category}_seed{int(seed)}"


def get_split_path(
    category: str,
    seed: int = 42,
    splits_dir: Union[str, Path] = "splits",
) -> Path:
    """Return path to splits/{category}_seed{seed}.json."""
    return Path(splits_dir) / f"{get_category_seed_tag(category, seed)}.json"


def verify_split_integrity(split_data: Dict[str, Any]) -> bool:
    """Verify cryptographic SHA-256 integrity hash of a split dictionary."""
    recorded_hash = split_data.get("integrity_hash")
    if not recorded_hash:
        return False

    temp = dict(split_data)
    temp.pop("integrity_hash", None)
    expected_hash = hashlib.sha256(json.dumps(temp, sort_keys=True).encode("utf-8")).hexdigest()
    return recorded_hash == expected_hash


def load_split_with_hash(
    category: str,
    seed: int = 42,
    splits_dir: Union[str, Path] = "splits",
    verify_hash: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Load split JSON for (category, seed) and return (split_data, integrity_hash)."""
    split_file = get_split_path(category, seed, splits_dir=splits_dir)
    if not split_file.exists():
        raise FileNotFoundError(
            f"Split file '{split_file}' not found. "
            f"Run 'python scripts/make_splits.py --categories {category} --seeds {seed}' first."
        )

    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    if verify_hash and not verify_split_integrity(split_data):
        raise ValueError(f"Integrity check failed for {split_file}! File may have been tampered with.")

    split_hash = str(split_data.get("integrity_hash", ""))
    return split_data, split_hash


def compute_config_hash(payload: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable dict."""
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_file_sha256(file_path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file on disk using streaming chunks."""
    path = Path(file_path)
    if not path.exists():
        return "missing"
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_patchcore_config_hash(
    backbone_name: str,
    layers: List[str],
    coreset_sampling_ratio: float,
    num_neighbors: int,
    seed: int,
    pretrained: bool = True,
) -> str:
    """Compute deterministic hash of PatchCore model architecture and hyper-parameters."""
    return compute_config_hash({
        "backbone_name": str(backbone_name),
        "layers": [str(l) for l in layers],
        "coreset_sampling_ratio": round(float(coreset_sampling_ratio), 6),
        "num_neighbors": int(num_neighbors),
        "seed": int(seed),
        "pretrained": bool(pretrained),
    })


def compute_yolo_model_hash(
    weights_path: Union[str, Path],
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int = 416,
) -> str:
    """Compute deterministic hash combining YOLO checkpoint bytes and inference settings."""
    weights_sha = compute_file_sha256(weights_path)
    return compute_config_hash({
        "weights_sha256": weights_sha,
        "conf_threshold": round(float(conf_threshold), 6),
        "iou_threshold": round(float(iou_threshold), 6),
        "imgsz": int(imgsz),
    })


def patchcore_cache_filename(
    category: str,
    seed: int,
    backbone_name: str,
    coreset_sampling_ratio: float,
    split_hash: str,
    model_cfg_hash: str,
) -> str:
    """Build cache stem (without .pt) incorporating category, seed, split hash, and model hash."""
    ratio_pct = int(round(float(coreset_sampling_ratio) * 100))
    sh = (split_hash or "nosplit")[:8]
    mh = (model_cfg_hash or "nocfg")[:8]
    return f"{category}_seed{int(seed)}_{backbone_name}_ratio{ratio_pct}_s{sh}_m{mh}"


def resolve_patchcore_cache_file(
    category: str,
    seed: int,
    backbone_name: str,
    coreset_sampling_ratio: float,
    split_hash: str,
    model_cfg_hash: str,
    cache_dir: Union[str, Path] = "results/cache/patchcore",
) -> Path:
    """Return exact Path to the expected PatchCore .pt cache file for this split & model."""
    stem = patchcore_cache_filename(
        category=category,
        seed=seed,
        backbone_name=backbone_name,
        coreset_sampling_ratio=coreset_sampling_ratio,
        split_hash=split_hash,
        model_cfg_hash=model_cfg_hash,
    )
    return Path(cache_dir) / f"{stem}.pt"


def yolo_dataset_dir(
    category: str,
    seed: int = 42,
    base_dir: Union[str, Path] = "data/yolo",
) -> Path:
    """Return path to data/yolo/{category}_seed{seed}."""
    return Path(base_dir) / get_category_seed_tag(category, seed)


def yolo_weights_path(
    category: str,
    seed: int = 42,
    weights_dir: Union[str, Path] = "weights/yolo",
) -> Path:
    """Return path to weights/yolo/{category}_seed{seed}_best.pt."""
    return Path(weights_dir) / f"{get_category_seed_tag(category, seed)}_best.pt"


def feature_table_path(
    category: str,
    seed: int = 42,
    results_dir: Union[str, Path] = "results",
) -> Path:
    """Return path to results/feature_table_{category}_seed{seed}.parquet."""
    return Path(results_dir) / f"feature_table_{get_category_seed_tag(category, seed)}.parquet"
