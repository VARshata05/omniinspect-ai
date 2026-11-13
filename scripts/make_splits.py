"""Deterministic data splitting and YOLO dataset conversion script for OmniInspect-AI.

Splits MVTec AD categories (bottle, hazelnut, tile from config) according to protocol:
  - patchcore_fit: 90% of train/good
  - normal_val: 10% of train/good
  - yolo_train: 5 defect images per KNOWN defect type + 20 train/good background
  - val/test: 30/70 split of remaining defect images and test/good images
Converts ground-truth masks to YOLO bounding boxes using connected components,
writes data/yolo/<category>/ with data.yaml, saves splits/<category>.json,
and prints a formatted summary count table.
"""

import os
import sys
import json
import shutil
import hashlib
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import cv2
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


def create_mock_category_data(
    base_dir: Path,
    category: str,
    known_types: List[str],
    unknown_types: List[str],
    num_train_good: int = 30,
    num_test_good: int = 15,
    num_defects_per_type: int = 10,
) -> None:
    """Generate deterministic synthetic MVTec images and masks for offline/test environments.

    Args:
        base_dir: Base directory (data/mvtec).
        category: Category name.
        known_types: List of known defect type names.
        unknown_types: List of unknown defect type names.
        num_train_good: Number of normal training samples to generate.
        num_test_good: Number of normal test samples to generate.
        num_defects_per_type: Number of defect samples per defect type.
    """
    cat_dir = base_dir / category
    train_good_dir = cat_dir / "train" / "good"
    test_good_dir = cat_dir / "test" / "good"
    train_good_dir.mkdir(parents=True, exist_ok=True)
    test_good_dir.mkdir(parents=True, exist_ok=True)

    # 1. Normal train images
    for i in range(num_train_good):
        img = np.full((224, 224, 3), fill_value=120 + (i % 20), dtype=np.uint8)
        # Draw nominal pattern
        cv2.circle(img, (112, 112), 50, (180, 180, 180), -1)
        cv2.imwrite(str(train_good_dir / f"{i:03d}.png"), img)

    # 2. Normal test images
    for i in range(num_test_good):
        img = np.full((224, 224, 3), fill_value=122 + (i % 15), dtype=np.uint8)
        cv2.circle(img, (112, 112), 50, (180, 180, 180), -1)
        cv2.imwrite(str(test_good_dir / f"{i:03d}.png"), img)

    # 3. Defect images + Ground truth masks
    all_defects = [(d, "known") for d in known_types] + [(d, "unknown") for d in unknown_types]
    for defect, _ in all_defects:
        defect_dir = cat_dir / "test" / defect
        gt_dir = cat_dir / "ground_truth" / defect
        defect_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        for i in range(num_defects_per_type):
            img = np.full((224, 224, 3), fill_value=120, dtype=np.uint8)
            cv2.circle(img, (112, 112), 50, (180, 180, 180), -1)

            # Defect location
            x_flaw = 60 + (i * 11) % 100
            y_flaw = 60 + (i * 13) % 100
            w_flaw = 20 + (i % 8)
            h_flaw = 20 + (i % 6)

            # Draw visual flaw (e.g. dark red flaw)
            img[y_flaw : y_flaw + h_flaw, x_flaw : x_flaw + w_flaw] = [40, 40, 220]
            cv2.imwrite(str(defect_dir / f"{i:03d}.png"), img)

            # Ground truth mask (255 at flaw, 0 background)
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[y_flaw : y_flaw + h_flaw, x_flaw : x_flaw + w_flaw] = 255
            cv2.imwrite(str(gt_dir / f"{i:03d}_mask.png"), mask)


def mask_to_yolo_boxes(
    mask_path: Path, img_width: int, img_height: int, class_idx: int, min_region_area: int = 10
) -> List[Tuple[int, float, float, float, float]]:
    """Convert a ground-truth binary mask into normalized YOLO bounding boxes.

    Uses connected components with statistics to filter out small noise regions.

    Args:
        mask_path: Path to ground-truth mask PNG.
        img_width: Width of source image in pixels.
        img_height: Height of source image in pixels.
        class_idx: Integer YOLO class ID.
        min_region_area: Minimum area in pixels to keep.

    Returns:
        List of (class_idx, x_center, y_center, width, height) normalized to [0, 1].
    """
    if not mask_path.exists():
        return []

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    # Threshold to binary (0 or 255)
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes: List[Tuple[int, float, float, float, float]] = []

    # Label 0 is background; iterate through positive connected components
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area < min_region_area:
            continue

        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]

        # Calculate normalized coordinates
        x_center = float(np.clip((x + w / 2.0) / img_width, 0.0, 1.0))
        y_center = float(np.clip((y + h / 2.0) / img_height, 0.0, 1.0))
        norm_w = float(np.clip(w / img_width, 0.0, 1.0))
        norm_h = float(np.clip(h / img_height, 0.0, 1.0))

        boxes.append((class_idx, x_center, y_center, norm_w, norm_h))

    return boxes


def make_splits_for_category(
    category: str,
    config: Dict[str, Any],
    create_mock_if_missing: bool = True,
    save_splits: bool = True,
) -> Dict[str, Any]:
    """Create strict leak-free splits and generate the YOLO dataset for a category.

    Protocol:
      1. patchcore_fit: 90% of train/good
      2. normal_val: 10% of train/good
      3. yolo_train: 5 defect images per KNOWN defect type + 20 train/good as background
      4. val/test: 30/70 split of remaining defect images and test/good images

    Args:
        category: MVTec category name (e.g. 'bottle').
        config: Loaded config dictionary.
        create_mock_if_missing: If True, generate mock data when category directory missing.

    Returns:
        Dictionary containing all split subsets, counts, and verification hash.
    """
    seed = config.get("system", {}).get("seed", 42)
    rng = np.random.RandomState(seed)

    data_dir = Path(config.get("paths", {}).get("data_dir", "data/mvtec"))
    cat_dir = data_dir / category

    part_cfg = config.get("dataset", {}).get("defect_partition", {}).get(category, {})
    known_types: List[str] = part_cfg.get("known", [])
    unknown_types: List[str] = part_cfg.get("unknown", [])

    if not cat_dir.exists() or not (cat_dir / "train" / "good").exists():
        if create_mock_if_missing:
            create_mock_category_data(data_dir, category, known_types, unknown_types)
        else:
            raise FileNotFoundError(f"MVTec AD directory '{cat_dir}' not found.")

    # -------------------------------------------------------------
    # Step 1: Train Good Splitting (PatchCore fit vs Normal val)
    # -------------------------------------------------------------
    train_good_files = sorted([str(p.as_posix()) for p in (cat_dir / "train" / "good").glob("*.png")])
    if not train_good_files:
        raise ValueError(f"No train normal images found in {cat_dir / 'train' / 'good'}")

    shuffled_train_good = list(train_good_files)
    rng.shuffle(shuffled_train_good)

    n_normal_val = max(1, int(round(0.10 * len(shuffled_train_good))))
    normal_val = sorted(shuffled_train_good[:n_normal_val])
    patchcore_fit = sorted(shuffled_train_good[n_normal_val:])

    # -------------------------------------------------------------
    # Step 2: YOLO Train (5 per KNOWN defect type + 20 train/good background)
    # -------------------------------------------------------------
    # Background: sample up to 20 from patchcore_fit deterministically
    num_bg = min(20, len(patchcore_fit))
    bg_candidates = list(patchcore_fit)
    rng.shuffle(bg_candidates)
    yolo_bg = sorted(bg_candidates[:num_bg])

    yolo_train_defects: List[Dict[str, Any]] = []
    remaining_defects_pool: List[Dict[str, Any]] = []

    # Process KNOWN defect types
    for defect in known_types:
        d_dir = cat_dir / "test" / defect
        d_files = sorted([str(p.as_posix()) for p in d_dir.glob("*.png")]) if d_dir.exists() else []
        shuffled_d = list(d_files)
        rng.shuffle(shuffled_d)

        num_known_train = min(5, len(shuffled_d))
        for p in shuffled_d[:num_known_train]:
            yolo_train_defects.append({"image": p, "defect_type": defect, "novelty": "known", "is_background": False})
        for p in shuffled_d[num_known_train:]:
            remaining_defects_pool.append({"image": p, "defect_type": defect, "novelty": "known", "label": 1})

    # Process UNKNOWN defect types (YOLO train gets ZERO unknown images)
    for defect in unknown_types:
        d_dir = cat_dir / "test" / defect
        d_files = sorted([str(p.as_posix()) for p in d_dir.glob("*.png")]) if d_dir.exists() else []
        shuffled_d = list(d_files)
        rng.shuffle(shuffled_d)

        for p in shuffled_d:
            remaining_defects_pool.append({"image": p, "defect_type": defect, "novelty": "unknown", "label": 1})

    # Assemble complete yolo_train list
    yolo_train: List[Dict[str, Any]] = list(yolo_train_defects)
    for bg_path in yolo_bg:
        yolo_train.append({"image": bg_path, "defect_type": "good", "novelty": "normal", "is_background": True})

    # -------------------------------------------------------------
    # Step 3: Val / Test 30/70 Splits (Remaining defects + test/good)
    # -------------------------------------------------------------
    test_good_files = sorted([str(p.as_posix()) for p in (cat_dir / "test" / "good").glob("*.png")])
    shuffled_test_good = list(test_good_files)
    rng.shuffle(shuffled_test_good)

    n_val_good = max(1, int(round(0.30 * len(shuffled_test_good)))) if len(shuffled_test_good) > 1 else 0
    val_good = [{"image": p, "defect_type": "good", "novelty": "normal", "label": 0} for p in shuffled_test_good[:n_val_good]]
    test_good = [{"image": p, "defect_type": "good", "novelty": "normal", "label": 0} for p in shuffled_test_good[n_val_good:]]

    # Split remaining defects 30/70 stratified by defect type
    val_defects: List[Dict[str, Any]] = []
    test_defects: List[Dict[str, Any]] = []

    all_defects_types = sorted(list({item["defect_type"] for item in remaining_defects_pool}))
    for d_type in all_defects_types:
        sub_items = [item for item in remaining_defects_pool if item["defect_type"] == d_type]
        shuffled_sub = list(sub_items)
        rng.shuffle(shuffled_sub)

        n_val_d = int(round(0.30 * len(shuffled_sub)))
        val_defects.extend(shuffled_sub[:n_val_d])
        test_defects.extend(shuffled_sub[n_val_d:])

    val_set = sorted(val_good + val_defects, key=lambda x: x["image"])
    test_set = sorted(test_good + test_defects, key=lambda x: x["image"])

    # -------------------------------------------------------------
    # Step 4: Strict Zero-Leakage Disjointness Assertions
    # -------------------------------------------------------------
    set_fit = set(patchcore_fit)
    set_nval = set(normal_val)
    set_yolo_defects = {x["image"] for x in yolo_train if not x["is_background"]}
    set_val = {x["image"] for x in val_set}
    set_test = {x["image"] for x in test_set}

    assert set_fit.isdisjoint(set_nval), "Leakage: patchcore_fit and normal_val overlap!"
    assert set_yolo_defects.isdisjoint(set_val), "Leakage: yolo_train defects and val overlap!"
    assert set_yolo_defects.isdisjoint(set_test), "Leakage: yolo_train defects and test overlap!"
    assert set_val.isdisjoint(set_test), "Leakage: val and test overlap!"

    # -------------------------------------------------------------
    # Step 5: Convert Masks to YOLO Boxes and Build YOLO Dataset Folder
    # -------------------------------------------------------------
    yolo_dir = Path("data/yolo") / category
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    for split_name in ["train", "val", "test"]:
        (yolo_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    class_to_idx = {name: idx for idx, name in enumerate(known_types)}

    def populate_yolo_partition(samples: List[Dict[str, Any]], partition_name: str) -> None:
        for item in samples:
            src_img_path = Path(item["image"])
            stem = src_img_path.stem
            defect_type = item["defect_type"]
            novelty = item["novelty"]

            dst_img_name = f"{defect_type}_{stem}.png"
            dst_img_path = yolo_dir / "images" / partition_name / dst_img_name
            shutil.copyfile(src_img_path, dst_img_path)

            dst_txt_path = yolo_dir / "labels" / partition_name / f"{defect_type}_{stem}.txt"

            if defect_type == "good" or novelty == "normal":
                # Background image -> empty label file
                dst_txt_path.write_text("", encoding="utf-8")
            elif novelty == "known" and defect_type in class_to_idx:
                # Find mask
                mask_path = cat_dir / "ground_truth" / defect_type / f"{stem}_mask.png"
                img = cv2.imread(str(src_img_path))
                h_img, w_img = img.shape[:2]
                boxes = mask_to_yolo_boxes(mask_path, w_img, h_img, class_to_idx[defect_type])

                lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in boxes]
                dst_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            else:
                # Unknown defect or unmapped class in val/test
                dst_txt_path.write_text("", encoding="utf-8")

    populate_yolo_partition(yolo_train, "train")
    populate_yolo_partition(val_set, "val")
    populate_yolo_partition(test_set, "test")

    # Write data.yaml
    yaml_dict = {
        "path": str(yolo_dir.resolve().as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(known_types),
        "names": {idx: name for idx, name in enumerate(known_types)},
    }
    with open(yolo_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(yaml_dict, f, sort_keys=False)

    # -------------------------------------------------------------
    # Step 6: Construct Split Payload & Save JSON
    # -------------------------------------------------------------
    counts = {
        "patchcore_fit": len(patchcore_fit),
        "normal_val": len(normal_val),
        "yolo_train_defects": len(yolo_train_defects),
        "yolo_train_bg": len(yolo_bg),
        "val_good": len(val_good),
        "val_defect_known": len([x for x in val_defects if x["novelty"] == "known"]),
        "val_defect_unknown": len([x for x in val_defects if x["novelty"] == "unknown"]),
        "test_good": len(test_good),
        "test_defect_known": len([x for x in test_defects if x["novelty"] == "known"]),
        "test_defect_unknown": len([x for x in test_defects if x["novelty"] == "unknown"]),
    }
    counts["total_unique_images"] = len(
        set(patchcore_fit) | set(normal_val) | {x["image"] for x in yolo_train} | set_val | set_test
    )

    split_payload = {
        "category": category,
        "seed": seed,
        "patchcore_fit": patchcore_fit,
        "normal_val": normal_val,
        "yolo_train": yolo_train,
        "val": val_set,
        "test": test_set,
        "known_defect_types": known_types,
        "unknown_defect_types": unknown_types,
        "counts": counts,
    }

    payload_str = json.dumps(split_payload, sort_keys=True)
    split_payload["integrity_hash"] = hashlib.sha256(payload_str.encode("utf-8")).hexdigest()

    if save_splits:
        splits_dir = Path("splits")
        splits_dir.mkdir(parents=True, exist_ok=True)
        out_file = splits_dir / f"{category}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(split_payload, f, indent=2)

    return split_payload


def print_summary_table(results: List[Dict[str, Any]]) -> None:
    """Print an ASCII formatted table of image counts per split set."""
    header = (
        f"{'Category':<10} | "
        f"{'PC Fit':<7} | "
        f"{'Norm Val':<8} | "
        f"{'YOLO Train (D/Bg)':<17} | "
        f"{'Val (G/Kn/Un)':<14} | "
        f"{'Test (G/Kn/Un)':<14} | "
        f"{'Total':<6}"
    )
    separator = "-" * len(header)
    print("\n" + separator)
    print("OmniInspect-AI Dataset Split Counts Table")
    print(separator)
    print(header)
    print(separator)

    for r in results:
        c = r["counts"]
        cat = r["category"]
        pc_fit = c["patchcore_fit"]
        n_val = c["normal_val"]
        y_train = f"{c['yolo_train_defects']}/{c['yolo_train_bg']}"
        val_str = f"{c['val_good']}/{c['val_defect_known']}/{c['val_defect_unknown']}"
        test_str = f"{c['test_good']}/{c['test_defect_known']}/{c['test_defect_unknown']}"
        tot = c["total_unique_images"]

        print(
            f"{cat:<10} | "
            f"{pc_fit:<7} | "
            f"{n_val:<8} | "
            f"{y_train:<17} | "
            f"{val_str:<14} | "
            f"{test_str:<14} | "
            f"{tot:<6}"
        )

    print(separator + "\n")


def main() -> None:
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Create deterministic MVTec AD splits and YOLO datasets.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["bottle", "hazelnut", "tile"],
        help="Categories to split (default: bottle hazelnut tile)",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--mock",
        action="store_true",
        default=True,
        help="Create deterministic synthetic MVTec data if category folder is missing",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    results = []

    for cat in args.categories:
        res = make_splits_for_category(cat, config, create_mock_if_missing=args.mock)
        results.append(res)

    print_summary_table(results)


if __name__ == "__main__":
    main()
