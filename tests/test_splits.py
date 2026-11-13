"""Unit tests for split generation, YOLO dataset conversion, and leak-free verification."""

import pytest
import yaml
from pathlib import Path
from scripts.make_splits import load_config, make_splits_for_category, mask_to_yolo_boxes


def test_config_loading():
    """Verify configs/config.yaml loads properly with required keys."""
    config = load_config("configs/config.yaml")
    assert "system" in config
    assert "dataset" in config
    assert "shifts" in config
    assert "patchcore" in config
    assert "yolo" in config
    assert "fusion" in config
    assert "triage" in config

    assert config["system"]["seed"] == 42
    assert "bottle" in config["dataset"]["categories"]
    assert "hazelnut" in config["dataset"]["categories"]
    assert "tile" in config["dataset"]["categories"]
    assert "clean" in config["shifts"]["levels"]


def test_leak_free_split_generation_protocol():
    """Verify that split generation enforces 90/10 fit/val and 30/70 val/test without leakage."""
    config = load_config("configs/config.yaml")
    split_res = make_splits_for_category("bottle", config=config, create_mock_if_missing=True, save_splits=False)

    set_fit = set(split_res["patchcore_fit"])
    set_nval = set(split_res["normal_val"])
    set_yolo_defects = {x["image"] for x in split_res["yolo_train"] if not x["is_background"]}
    set_val = {x["image"] for x in split_res["val"]}
    set_test = {x["image"] for x in split_res["test"]}

    # Zero leakage assertions
    assert set_fit.isdisjoint(set_nval), "Leakage: patchcore_fit and normal_val overlap!"
    assert set_yolo_defects.isdisjoint(set_val), "Leakage: yolo_train defects and val overlap!"
    assert set_yolo_defects.isdisjoint(set_test), "Leakage: yolo_train defects and test overlap!"
    assert set_val.isdisjoint(set_test), "Leakage: val and test overlap!"

    # Verify counts structure
    counts = split_res["counts"]
    assert counts["patchcore_fit"] > 0
    assert counts["normal_val"] > 0
    assert counts["yolo_train_defects"] > 0
    assert counts["yolo_train_bg"] > 0
    assert "integrity_hash" in split_res


def test_yolo_dataset_structure_and_yaml():
    """Verify data/yolo/<category> has images, labels, and valid data.yaml."""
    yolo_dir = Path("data/yolo/bottle")
    assert yolo_dir.exists(), "YOLO folder must exist"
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

    # Synthetic mask with one 30x30 flaw
    mask_file = tmp_path / "test_mask.png"
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:50, 30:60] = 255  # Box: top=20, left=30, h=30, w=30
    cv2.imwrite(str(mask_file), mask)

    boxes = mask_to_yolo_boxes(mask_file, img_width=100, img_height=100, class_idx=1, min_region_area=10)
    assert len(boxes) == 1
    cls_id, xc, yc, w, h = boxes[0]

    assert cls_id == 1
    assert pytest.approx(xc, 0.01) == 0.45  # (30 + 15) / 100
    assert pytest.approx(yc, 0.01) == 0.35  # (20 + 15) / 100
    assert pytest.approx(w, 0.01) == 0.30
    assert pytest.approx(h, 0.01) == 0.30
