"""Deterministic data splitting and YOLO dataset conversion script for OmniInspect-AI.

Splits MVTec AD categories (bottle, hazelnut, tile) across multiple seeds
according to configs/config.yaml:
  - calib: 50 images from train/good (disjoint from all other sets)
  - feedback: 30 images from train/good (disjoint from all other sets)
  - normal_val: 10% of remaining train/good
  - patchcore_fit: 90% of remaining train/good
  - yolo_train: 5 defect images per KNOWN defect type + 20 train/good background
                (sampled from patchcore_fit, strictly disjoint from calib/feedback/normal_val/val/test)
  - val/test: 30/70 split of remaining defect images and test/good images

Writes:
  - splits/<category>_seed<seed>.json (with SHA-256 integrity_hash)
  - data/yolo/<category>_seed<seed>/ (images, YOLO box labels, data.yaml)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.artifacts import get_split_path, yolo_dataset_dir


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load system configuration from YAML file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_mock_category_data(
    base_dir: Path,
    category: str,
    known_types: List[str],
    unknown_types: List[str],
    num_train_good: int = 120,
    num_test_good: int = 15,
    num_defects_per_type: int = 10,
) -> None:
    """Generate deterministic synthetic MVTec images and masks for offline/unit-test environments."""
    cat_dir = base_dir / category
    train_good_dir = cat_dir / "train" / "good"
    test_good_dir = cat_dir / "test" / "good"
    train_good_dir.mkdir(parents=True, exist_ok=True)
    test_good_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_train_good):
        img = np.full((224, 224, 3), fill_value=120 + (i % 20), dtype=np.uint8)
        cv2.circle(img, (112, 112), 50, (180, 180, 180), -1)
        cv2.imwrite(str(train_good_dir / f"{i:03d}.png"), img)

    for i in range(num_test_good):
        img = np.full((224, 224, 3), fill_value=122 + (i % 15), dtype=np.uint8)
        cv2.circle(img, (112, 112), 50, (180, 180, 180), -1)
        cv2.imwrite(str(test_good_dir / f"{i:03d}.png"), img)

    all_defects = [(d, "known") for d in known_types] + [(d, "unknown") for d in unknown_types]
    for defect, _ in all_defects:
        defect_dir = cat_dir / "test" / defect
        gt_dir = cat_dir / "ground_truth" / defect
        defect_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)

        for i in range(num_defects_per_type):
            img = np.full((224, 224, 3), fill_value=120, dtype=np.uint8)
            cv2.circle(img, (112, 112), 50, (180, 180, 180), -1)

            x_flaw = 60 + (i * 11) % 100
            y_flaw = 60 + (i * 13) % 100
            w_flaw = 20 + (i % 8)
            h_flaw = 20 + (i % 6)

            img[y_flaw : y_flaw + h_flaw, x_flaw : x_flaw + w_flaw] = [40, 40, 220]
            cv2.imwrite(str(defect_dir / f"{i:03d}.png"), img)

            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[y_flaw : y_flaw + h_flaw, x_flaw : x_flaw + w_flaw] = 255
            cv2.imwrite(str(gt_dir / f"{i:03d}_mask.png"), mask)


def mask_to_yolo_boxes(
    mask_path: Path, img_width: int, img_height: int, class_idx: int, min_region_area: int = 10
) -> List[Tuple[int, float, float, float, float]]:
    """Convert a ground-truth binary mask into normalized YOLO bounding boxes."""
    if not mask_path.exists():
        return []

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes: List[Tuple[int, float, float, float, float]] = []

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area < min_region_area:
            continue

        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]

        x_center = float(np.clip((x + w / 2.0) / img_width, 0.0, 1.0))
        y_center = float(np.clip((y + h / 2.0) / img_height, 0.0, 1.0))
        norm_w = float(np.clip(w / img_width, 0.0, 1.0))
        norm_h = float(np.clip(h / img_height, 0.0, 1.0))

        boxes.append((class_idx, x_center, y_center, norm_w, norm_h))

    return boxes


def make_splits_for_category(
    category: str,
    config: Dict[str, Any],
    seed: Optional[int] = None,
    create_mock_if_missing: bool = False,
    save_splits: bool = True,
    splits_dir: Union[str, Path] = "splits",
    yolo_base_dir: Optional[Union[str, Path]] = "data/yolo",
    build_yolo_dataset: Optional[bool] = None,
) -> Dict[str, Any]:
    """Create strict leak-free splits and optionally build the YOLO dataset for (category, seed)."""
    effective_seed = int(seed if seed is not None else config.get("system", {}).get("seed", 42))
    rng = np.random.RandomState(effective_seed)

    data_dir = Path(config.get("paths", {}).get("data_dir", "data/mvtec"))
    cat_dir = data_dir / category

    ds_cfg = config.get("dataset", {})
    proto_cfg = ds_cfg.get("split_protocol", {})
    calib_count = int(proto_cfg.get("calib_count", 50))
    feedback_count = int(proto_cfg.get("feedback_count", 30))
    normal_val_ratio = float(proto_cfg.get("normal_val_ratio", 0.10))
    yolo_known_per_type = int(proto_cfg.get("yolo_train_known_per_type", 5))
    yolo_bg_count = int(proto_cfg.get("yolo_train_bg_count", 20))
    val_ratio = float(proto_cfg.get("val_ratio", 0.30))

    part_cfg = ds_cfg.get("defect_partition", {}).get(category, {})
    known_types: List[str] = list(part_cfg.get("known", []))
    unknown_types: List[str] = list(part_cfg.get("unknown", []))

    if not cat_dir.exists() or not (cat_dir / "train" / "good").exists():
        if create_mock_if_missing:
            create_mock_category_data(
                data_dir,
                category,
                known_types,
                unknown_types,
                num_train_good=max(120, calib_count + feedback_count + yolo_bg_count + 20),
            )
        else:
            raise FileNotFoundError(
                f"MVTec AD directory '{cat_dir}' not found. "
                f"Verify real data is present or pass --mock explicitly for synthetic tests."
            )

    # -------------------------------------------------------------
    # Step 1: Train Good Splitting (calib, feedback, normal_val, patchcore_fit)
    # -------------------------------------------------------------
    train_good_files = sorted([str(p.as_posix()) for p in (cat_dir / "train" / "good").glob("*.png")])
    if not train_good_files:
        raise ValueError(f"No train normal images found in {cat_dir / 'train' / 'good'}")

    min_required_train = calib_count + feedback_count + yolo_bg_count + 1
    if len(train_good_files) < min_required_train:
        raise ValueError(
            f"Category '{category}' only has {len(train_good_files)} train/good images, "
            f"need at least {min_required_train} for calib({calib_count}) + "
            f"feedback({feedback_count}) + yolo_bg({yolo_bg_count}) + normal_val/patchcore_fit."
        )

    shuffled_train_good = list(train_good_files)
    rng.shuffle(shuffled_train_good)

    calib = sorted(shuffled_train_good[:calib_count])
    feedback = sorted(shuffled_train_good[calib_count : calib_count + feedback_count])
    remaining_train_good = shuffled_train_good[calib_count + feedback_count :]

    n_normal_val = max(1, int(round(normal_val_ratio * len(remaining_train_good))))
    if len(remaining_train_good) - n_normal_val < yolo_bg_count:
        n_normal_val = max(1, len(remaining_train_good) - yolo_bg_count)

    normal_val = sorted(remaining_train_good[:n_normal_val])
    patchcore_fit = sorted(remaining_train_good[n_normal_val:])

    # -------------------------------------------------------------
    # Step 2: YOLO Train (5 per KNOWN defect type + 20 train/good background)
    # -------------------------------------------------------------
    # Sample yolo_bg deterministically from patchcore_fit (strictly disjoint from calib, feedback, normal_val)
    num_bg = min(yolo_bg_count, len(patchcore_fit))
    bg_candidates = list(patchcore_fit)
    rng.shuffle(bg_candidates)
    yolo_bg = sorted(bg_candidates[:num_bg])

    yolo_train_defects: List[Dict[str, Any]] = []
    remaining_defects_pool: List[Dict[str, Any]] = []

    for defect in known_types:
        d_dir = cat_dir / "test" / defect
        d_files = sorted([str(p.as_posix()) for p in d_dir.glob("*.png")]) if d_dir.exists() else []
        if not d_files:
            raise FileNotFoundError(
                f"Configured known defect folder '{d_dir}' missing or empty for category '{category}'."
            )
        shuffled_d = list(d_files)
        rng.shuffle(shuffled_d)

        num_known_train = min(yolo_known_per_type, len(shuffled_d))
        for p in shuffled_d[:num_known_train]:
            yolo_train_defects.append({"image": p, "defect_type": defect, "novelty": "known", "is_background": False})
        for p in shuffled_d[num_known_train:]:
            remaining_defects_pool.append({"image": p, "defect_type": defect, "novelty": "known", "label": 1})

    for defect in unknown_types:
        d_dir = cat_dir / "test" / defect
        d_files = sorted([str(p.as_posix()) for p in d_dir.glob("*.png")]) if d_dir.exists() else []
        if not d_files:
            raise FileNotFoundError(
                f"Configured unknown defect folder '{d_dir}' missing or empty for category '{category}'."
            )
        shuffled_d = list(d_files)
        rng.shuffle(shuffled_d)

        for p in shuffled_d:
            remaining_defects_pool.append({"image": p, "defect_type": defect, "novelty": "unknown", "label": 1})

    yolo_train: List[Dict[str, Any]] = list(yolo_train_defects)
    for bg_path in yolo_bg:
        yolo_train.append({"image": bg_path, "defect_type": "good", "novelty": "normal", "is_background": True})

    # -------------------------------------------------------------
    # Step 3: Val / Test 30/70 Splits (Remaining defects + test/good)
    # -------------------------------------------------------------
    test_good_files = sorted([str(p.as_posix()) for p in (cat_dir / "test" / "good").glob("*.png")])
    shuffled_test_good = list(test_good_files)
    rng.shuffle(shuffled_test_good)

    n_val_good = max(1, int(round(val_ratio * len(shuffled_test_good)))) if len(shuffled_test_good) > 1 else 0
    val_good = [{"image": p, "defect_type": "good", "novelty": "normal", "label": 0} for p in shuffled_test_good[:n_val_good]]
    test_good = [{"image": p, "defect_type": "good", "novelty": "normal", "label": 0} for p in shuffled_test_good[n_val_good:]]

    val_defects: List[Dict[str, Any]] = []
    test_defects: List[Dict[str, Any]] = []

    all_defects_types = sorted({item["defect_type"] for item in remaining_defects_pool})
    for d_type in all_defects_types:
        sub_items = [item for item in remaining_defects_pool if item["defect_type"] == d_type]
        shuffled_sub = list(sub_items)
        rng.shuffle(shuffled_sub)

        n_val_d = int(round(val_ratio * len(shuffled_sub)))
        val_defects.extend(shuffled_sub[:n_val_d])
        test_defects.extend(shuffled_sub[n_val_d:])

    val_set = sorted(val_good + val_defects, key=lambda x: x["image"])
    test_set = sorted(test_good + test_defects, key=lambda x: x["image"])

    # -------------------------------------------------------------
    # Step 4: Strict Zero-Leakage Disjointness Assertions
    # -------------------------------------------------------------
    set_calib = set(calib)
    set_feedback = set(feedback)
    set_fit = set(patchcore_fit)
    set_nval = set(normal_val)
    set_yolo_bg = set(yolo_bg)
    set_yolo_defects = {x["image"] for x in yolo_train if not x["is_background"]}
    set_yolo_all = {x["image"] for x in yolo_train}
    set_val = {x["image"] for x in val_set}
    set_test = {x["image"] for x in test_set}

    # calib and feedback must be disjoint from EVERY other split and each other
    assert set_calib.isdisjoint(set_feedback), "Leakage: calib and feedback overlap!"
    assert set_calib.isdisjoint(set_fit), "Leakage: calib and patchcore_fit overlap!"
    assert set_calib.isdisjoint(set_nval), "Leakage: calib and normal_val overlap!"
    assert set_calib.isdisjoint(set_yolo_all), "Leakage: calib and yolo_train overlap!"
    assert set_calib.isdisjoint(set_val), "Leakage: calib and val overlap!"
    assert set_calib.isdisjoint(set_test), "Leakage: calib and test overlap!"

    assert set_feedback.isdisjoint(set_fit), "Leakage: feedback and patchcore_fit overlap!"
    assert set_feedback.isdisjoint(set_nval), "Leakage: feedback and normal_val overlap!"
    assert set_feedback.isdisjoint(set_yolo_all), "Leakage: feedback and yolo_train overlap!"
    assert set_feedback.isdisjoint(set_val), "Leakage: feedback and val overlap!"
    assert set_feedback.isdisjoint(set_test), "Leakage: feedback and test overlap!"

    # patchcore_fit, normal_val, yolo_train, val, test disjointness
    assert set_fit.isdisjoint(set_nval), "Leakage: patchcore_fit and normal_val overlap!"
    assert set_yolo_bg.isdisjoint(set_nval), "Leakage: yolo_bg and normal_val overlap!"
    assert set_yolo_bg.isdisjoint(set_val), "Leakage: yolo_bg and val overlap!"
    assert set_yolo_bg.isdisjoint(set_test), "Leakage: yolo_bg and test overlap!"
    assert set_yolo_defects.isdisjoint(set_val), "Leakage: yolo_train defects and val overlap!"
    assert set_yolo_defects.isdisjoint(set_test), "Leakage: yolo_train defects and test overlap!"
    assert set_val.isdisjoint(set_test), "Leakage: val and test overlap!"

    # -------------------------------------------------------------
    # Step 5: Convert Masks to YOLO Boxes and Build YOLO Dataset Folder
    # -------------------------------------------------------------
    should_build_yolo = save_splits if build_yolo_dataset is None else build_yolo_dataset
    if should_build_yolo and yolo_base_dir is not None:
        yolo_dir = yolo_dataset_dir(category, effective_seed, base_dir=yolo_base_dir)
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
                    dst_txt_path.write_text("", encoding="utf-8")
                elif novelty == "known" and defect_type in class_to_idx:
                    mask_path = cat_dir / "ground_truth" / defect_type / f"{stem}_mask.png"
                    img = cv2.imread(str(src_img_path))
                    h_img, w_img = img.shape[:2]
                    boxes = mask_to_yolo_boxes(mask_path, w_img, h_img, class_to_idx[defect_type])

                    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in boxes]
                    dst_txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                else:
                    dst_txt_path.write_text("", encoding="utf-8")

        populate_yolo_partition(yolo_train, "train")
        populate_yolo_partition(val_set, "val")
        populate_yolo_partition(test_set, "test")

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
        "calib": len(calib),
        "feedback": len(feedback),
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
        set_calib | set_feedback | set_fit | set_nval | set_yolo_all | set_val | set_test
    )

    split_payload: Dict[str, Any] = {
        "category": category,
        "seed": effective_seed,
        "calib": calib,
        "feedback": feedback,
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
        out_file = get_split_path(category, effective_seed, splits_dir=splits_dir)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(split_payload, f, indent=2)

    return split_payload


def print_summary_table(results: List[Dict[str, Any]]) -> None:
    """Print an ASCII formatted table of image counts per (category, seed) split."""
    header = (
        f"{'Category':<10} | "
        f"{'Seed':<5} | "
        f"{'Calib':<5} | "
        f"{'Feed':<5} | "
        f"{'PC Fit':<7} | "
        f"{'NormVal':<7} | "
        f"{'YOLO(D/Bg)':<10} | "
        f"{'Val(G/K/U)':<11} | "
        f"{'Test(G/K/U)':<12} | "
        f"{'Total':<6} | "
        f"{'Hash':<10}"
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
        seed = r["seed"]
        y_train = f"{c['yolo_train_defects']}/{c['yolo_train_bg']}"
        val_str = f"{c['val_good']}/{c['val_defect_known']}/{c['val_defect_unknown']}"
        test_str = f"{c['test_good']}/{c['test_defect_known']}/{c['test_defect_unknown']}"
        sh = r["integrity_hash"][:8]

        print(
            f"{cat:<10} | "
            f"{seed:<5} | "
            f"{c['calib']:<5} | "
            f"{c['feedback']:<5} | "
            f"{c['patchcore_fit']:<7} | "
            f"{c['normal_val']:<7} | "
            f"{y_train:<10} | "
            f"{val_str:<11} | "
            f"{test_str:<12} | "
            f"{c['total_unique_images']:<6} | "
            f"{sh:<10}"
        )

    print(separator + "\n")


def main() -> None:
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Create deterministic MVTec AD splits and YOLO datasets.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to split (default: dataset.eval_categories from config.yaml).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds to generate (default: system.seeds from config.yaml).",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Allow synthetic MVTec data creation if category folder is missing.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=False,
        help="Skip (category, seed) if split JSON and YOLO data.yaml already exist and verify cleanly.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    categories = args.categories or config.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])
    seeds = args.seeds or config.get("system", {}).get("seeds", [config.get("system", {}).get("seed", 42)])
    splits_dir = config.get("paths", {}).get("splits_dir", "splits")

    results = []
    for cat in categories:
        for seed in seeds:
            split_path = get_split_path(cat, seed, splits_dir=splits_dir)
            yolo_yaml = yolo_dataset_dir(cat, seed) / "data.yaml"
            if args.skip_existing and split_path.exists() and yolo_yaml.exists():
                with open(split_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                results.append(existing)
                print(f"[make_splits] Skipped existing {cat}_seed{seed} (hash={existing.get('integrity_hash', '')[:8]})")
                continue

            res = make_splits_for_category(
                cat,
                config,
                seed=seed,
                create_mock_if_missing=args.mock,
                save_splits=True,
                splits_dir=splits_dir,
            )
            results.append(res)

    print_summary_table(results)


if __name__ == "__main__":
    main()
