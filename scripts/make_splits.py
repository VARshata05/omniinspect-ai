"""Deterministic dataset splitting script for OmniInspect-AI.

Enforces strict zero-leakage partitions between normal train, normal validation,
and test sets (known defects vs novel/unknown defects), saving fixed split records
to `splits/{category}.json`.
"""

import os
import sys
import json
import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional
import yaml
import numpy as np


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load system configuration from YAML file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Configuration dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_mock_category_data(base_dir: Path, category: str, known_types: List[str], unknown_types: List[str]) -> None:
    """Create lightweight mock image files for CPU testing and CI reproducibility.

    Args:
        base_dir: Base dataset directory (e.g. data/mvtec).
        category: MVTec AD category name.
        known_types: List of known defect type names.
        unknown_types: List of unknown/novel defect type names.
    """
    import cv2

    cat_dir = base_dir / category
    train_good_dir = cat_dir / "train" / "good"
    test_good_dir = cat_dir / "test" / "good"
    train_good_dir.mkdir(parents=True, exist_ok=True)
    test_good_dir.mkdir(parents=True, exist_ok=True)

    # 10 train normal images
    for i in range(10):
        img = np.full((128, 128, 3), fill_value=128 + i * 2, dtype=np.uint8)
        cv2.imwrite(str(train_good_dir / f"{i:03d}.png"), img)

    # 4 test normal images
    for i in range(4):
        img = np.full((128, 128, 3), fill_value=130 + i * 2, dtype=np.uint8)
        cv2.imwrite(str(test_good_dir / f"{i:03d}.png"), img)

    # Defect images
    all_defects = [(d, "known") for d in known_types] + [(d, "unknown") for d in unknown_types]
    for defect, _ in all_defects:
        defect_dir = cat_dir / "test" / defect
        gt_dir = cat_dir / "ground_truth" / defect
        defect_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        for i in range(3):
            img = np.full((128, 128, 3), fill_value=120, dtype=np.uint8)
            # Add synthetic flaw
            img[40:60, 40:60] = [255, 0, 0]
            cv2.imwrite(str(defect_dir / f"{i:03d}.png"), img)

            mask = np.zeros((128, 128), dtype=np.uint8)
            mask[40:60, 40:60] = 255
            cv2.imwrite(str(gt_dir / f"{i:03d}_mask.png"), mask)


def make_splits(
    category: str,
    config_path: str = "configs/config.yaml",
    create_mock_if_missing: bool = False,
    val_ratio: float = 0.20,
) -> Dict[str, Any]:
    """Generate deterministic, leak-free splits for a given category.

    Args:
        category: MVTec category name (e.g. 'bottle').
        config_path: Path to config.yaml.
        create_mock_if_missing: If True and data is absent, create synthetic dataset.
        val_ratio: Fraction of normal training samples held out for normal validation.

    Returns:
        Split dictionary containing partitioned file paths and verification hash.
    """
    config = load_config(config_path)
    seed = config.get("system", {}).get("seed", 42)
    rng = np.random.RandomState(seed)

    data_dir = Path(config.get("paths", {}).get("data_dir", "data/mvtec"))
    splits_dir = Path(config.get("paths", {}).get("splits_dir", "splits"))
    splits_dir.mkdir(parents=True, exist_ok=True)

    part_cfg = config.get("dataset", {}).get("defect_partition", {}).get(category, {})
    known_types = part_cfg.get("known", [])
    unknown_types = part_cfg.get("unknown", [])

    cat_dir = data_dir / category
    if not cat_dir.exists():
        if create_mock_if_missing:
            create_mock_category_data(data_dir, category, known_types, unknown_types)
        else:
            raise FileNotFoundError(
                f"Dataset directory '{cat_dir}' not found. "
                "Download MVTec AD to data/mvtec or pass create_mock_if_missing=True."
            )

    # 1. Train Good
    train_good_files = sorted([str(p.as_posix()) for p in (cat_dir / "train" / "good").glob("*.png")])
    if not train_good_files:
        raise ValueError(f"No train normal images found in {cat_dir / 'train' / 'good'}")

    shuffled = list(train_good_files)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio))
    val_normal = sorted(shuffled[:n_val])
    train_normal = sorted(shuffled[n_val:])

    # 2. Test Good
    test_normal = sorted([str(p.as_posix()) for p in (cat_dir / "test" / "good").glob("*.png")])

    # 3. Known vs Unknown Defect Test Sets
    test_known: List[Dict[str, str]] = []
    test_unknown: List[Dict[str, str]] = []

    for defect in known_types:
        d_dir = cat_dir / "test" / defect
        if d_dir.exists():
            for p in sorted(d_dir.glob("*.png")):
                test_known.append({"image": str(p.as_posix()), "defect_type": defect, "novelty": "known"})

    for defect in unknown_types:
        d_dir = cat_dir / "test" / defect
        if d_dir.exists():
            for p in sorted(d_dir.glob("*.png")):
                test_unknown.append({"image": str(p.as_posix()), "defect_type": defect, "novelty": "unknown"})

    # 4. Strict Leakage Verification
    train_set = set(train_normal)
    val_set = set(val_normal)
    test_good_set = set(test_normal)
    known_set = {item["image"] for item in test_known}
    unknown_set = {item["image"] for item in test_unknown}

    assert train_set.isdisjoint(val_set), "LEAKAGE: train_normal and val_normal overlap!"
    assert train_set.isdisjoint(test_good_set), "LEAKAGE: train_normal and test_normal overlap!"
    assert val_set.isdisjoint(test_good_set), "LEAKAGE: val_normal and test_normal overlap!"
    assert known_set.isdisjoint(unknown_set), "LEAKAGE: test_known and test_unknown overlap!"

    split_payload = {
        "category": category,
        "seed": seed,
        "train_normal": train_normal,
        "val_normal": val_normal,
        "test_normal": test_normal,
        "test_known_defects": test_known,
        "test_unknown_defects": test_unknown,
        "summary": {
            "num_train_normal": len(train_normal),
            "num_val_normal": len(val_normal),
            "num_test_normal": len(test_normal),
            "num_test_known": len(test_known),
            "num_test_unknown": len(test_unknown),
        },
    }

    # Generate split content hash for integrity validation
    content_str = json.dumps(split_payload, sort_keys=True)
    split_payload["integrity_hash"] = hashlib.sha256(content_str.encode("utf-8")).hexdigest()

    out_file = splits_dir / f"{category}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)

    return split_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate leak-free MVTec AD splits.")
    parser.add_argument("--category", type=str, default="bottle", help="MVTec category name")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--mock", action="store_true", help="Generate synthetic mock data if real dataset absent")
    args = parser.parse_args()

    result = make_splits(args.category, args.config, create_mock_if_missing=args.mock)
    print(f"Generated split for '{args.category}': {result['summary']}")

