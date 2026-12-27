"""Unit tests for split generation, YOLO dataset conversion, and leak-free verification."""

import json
from pathlib import Path

import pytest
import yaml

from scripts.make_splits import load_config, make_splits_for_category, mask_to_yolo_boxes
from src.data.dataset import verify_split_integrity


def test_config_loading():
    """Verify configs/config.yaml loads properly with required keys and split protocol."""
    config = load_config("configs/config.yaml")
    assert "system" in config
    assert "dataset" in config
    assert "shifts" in config
    assert "patchcore" in config
    assert "yolo" in config
    assert "fusion" in config
    assert "triage" in config

    assert config["system"]["seed"] == 42
    assert config["system"]["seeds"] == [42, 123, 456]
    assert config["dataset"]["eval_categories"] == ["bottle", "hazelnut", "tile"]
    assert config["dataset"]["split_protocol"]["calib_count"] == 50
    assert config["dataset"]["split_protocol"]["feedback_count"] == 30
    assert config["dataset"]["defect_partition"]["tile"]["known"] == ["crack", "glue_strip"]
    assert "clean" in config["shifts"]["levels"]


def _assert_zero_overlap(split_res: dict, expected_calib: int = 50, expected_feedback: int = 30) -> None:
    """Assert strict zero-overlap across every partition in a split payload."""
    set_calib = set(split_res["calib"])
    set_feedback = set(split_res["feedback"])
    set_fit = set(split_res["patchcore_fit"])
    set_nval = set(split_res["normal_val"])
    set_yolo_bg = {x["image"] for x in split_res["yolo_train"] if x.get("is_background")}
    set_yolo_defects = {x["image"] for x in split_res["yolo_train"] if not x.get("is_background")}
    set_yolo_all = {x["image"] for x in split_res["yolo_train"]}
    set_val = {x["image"] for x in split_res["val"]}
    set_test = {x["image"] for x in split_res["test"]}

    assert len(set_calib) == expected_calib
    assert len(set_feedback) == expected_feedback

    # calib and feedback must be disjoint from every other partition and from each other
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


def test_leak_free_split_generation_protocol():
    """Verify split protocol produces disjoint calib (50), feedback (30), fit, val, test in-memory."""
    config = load_config("configs/config.yaml")
    split_res = make_splits_for_category(
        "bottle",
        config=config,
        seed=42,
        create_mock_if_missing=True,
        save_splits=False,
        build_yolo_dataset=False,
    )

    _assert_zero_overlap(split_res, expected_calib=50, expected_feedback=30)
    counts = split_res["counts"]
    assert counts["calib"] == 50
    assert counts["feedback"] == 30
    assert counts["patchcore_fit"] > 0
    assert counts["normal_val"] > 0
    assert counts["yolo_train_defects"] > 0
    assert counts["yolo_train_bg"] == 20
    assert verify_split_integrity(split_res) is True


@pytest.mark.parametrize("category", ["bottle", "hazelnut", "tile"])
@pytest.mark.parametrize("seed", [42, 123, 456])
def test_saved_splits_zero_overlap_and_integrity(category: str, seed: int):
    """Verify every generated splits/{category}_seed{seed}.json has valid hash and zero overlap."""
    split_path = Path("splits") / f"{category}_seed{seed}.json"
    if not split_path.exists():
        pytest.skip(f"{split_path} not yet generated")

    with open(split_path, "r", encoding="utf-8") as f:
        split_res = json.load(f)

    assert verify_split_integrity(split_res) is True
    assert split_res["category"] == category
    assert split_res["seed"] == seed
    _assert_zero_overlap(split_res, expected_calib=50, expected_feedback=30)


def test_seeds_produce_distinct_splits():
    """Verify seeds 42, 123, 456 yield distinct split partitions and integrity hashes."""
    paths = [Path("splits") / f"bottle_seed{s}.json" for s in (42, 123, 456)]
    if not all(p.exists() for p in paths):
        pytest.skip("Not all bottle seed splits exist yet")

    hashes = set()
    calibs = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        hashes.add(d["integrity_hash"])
        calibs.append(tuple(d["calib"]))

    assert len(hashes) == 3
    assert len(set(calibs)) == 3


def test_yolo_dataset_structure_and_yaml():
    """Verify data/yolo/<category>_seed42 has images, labels, and valid data.yaml."""
    yolo_dir = Path("data/yolo/bottle_seed42")
    if not yolo_dir.exists():
        pytest.skip("data/yolo/bottle_seed42 not yet generated")
    assert (yolo_dir / "images" / "train").exists()
    assert (yolo_dir / "labels" / "train").exists()
    assert (yolo_dir / "data.yaml").exists()

    with open(yolo_dir / "data.yaml", "r", encoding="utf-8") as f:
        yolo_cfg = yaml.safe_load(f)

    assert "train" in yolo_cfg
    assert "val" in yolo_cfg
    assert "names" in yolo_cfg
    assert yolo_cfg["nc"] == 2
    assert yolo_cfg["names"][0] == "broken_large"
    assert yolo_cfg["names"][1] == "broken_small"


def test_mask_to_yolo_boxes_conversion(tmp_path):
    """Verify connected components mask to bounding box conversion."""
    import cv2
    import numpy as np

    mask_file = tmp_path / "test_mask.png"
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:50, 30:60] = 255
    cv2.imwrite(str(mask_file), mask)

    boxes = mask_to_yolo_boxes(mask_file, img_width=100, img_height=100, class_idx=1, min_region_area=10)
    assert len(boxes) == 1
    cls_id, xc, yc, w, h = boxes[0]

    assert cls_id == 1
    assert pytest.approx(xc, 0.01) == 0.45
    assert pytest.approx(yc, 0.01) == 0.35
    assert pytest.approx(w, 0.01) == 0.30
    assert pytest.approx(h, 0.01) == 0.30
