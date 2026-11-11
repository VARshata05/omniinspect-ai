"""Unit tests for MVTecSplitDataset loader and split integrity enforcement."""

import pytest
import json
import torch
from pathlib import Path
from src.data.dataset import MVTecSplitDataset, verify_split_integrity


def test_split_integrity_validation():
    """Verify that split hash check passes on valid split and fails on modified file."""
    split_path = Path("splits/bottle.json")
    assert split_path.exists(), "splits/bottle.json must exist"

    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert verify_split_integrity(data) is True

    # Tamper with the split
    tampered = dict(data)
    tampered["patchcore_fit"] = tampered["patchcore_fit"][:-1]
    assert verify_split_integrity(tampered) is False


def test_dataset_loading_modes():
    """Verify that patchcore_fit, val, and test partitions load with expected shapes and types."""
    # 1. PatchCore fit partition (normal training)
    train_ds = MVTecSplitDataset(category="bottle", split_type="patchcore_fit", image_size=(128, 128))
    assert len(train_ds) > 0
    item = train_ds[0]
    assert "image" in item
    assert "label" in item
    assert item["label"] == 0
    assert item["novelty"] == "normal"
    assert item["image"].shape == (3, 128, 128)
    assert isinstance(item["image"], torch.Tensor)

    # 2. Test partition
    test_ds = MVTecSplitDataset(category="bottle", split_type="test", image_size=(128, 128))
    assert len(test_ds) > 0

    # Check that both normal and defect samples exist in test
    labels = {test_ds[i]["label"] for i in range(len(test_ds))}
    assert 0 in labels and 1 in labels

    # 3. YOLO Train partition
    yolo_ds = MVTecSplitDataset(category="bottle", split_type="yolo_train", image_size=(128, 128))
    assert len(yolo_ds) > 0


def test_dataset_shift_transform():
    """Verify that illumination shift transforms are applied when requested."""
    shift_config = {
        "mild_dim": {
            "brightness_factor": 0.5,
            "contrast_factor": 0.8,
            "gamma": 0.7,
            "color_temp_kelvin": 6500.0,
        }
    }
    ds_clean = MVTecSplitDataset(category="bottle", split_type="patchcore_fit", shift_name="clean", image_size=(64, 64))
    ds_shifted = MVTecSplitDataset(
        category="bottle",
        split_type="patchcore_fit",
        shift_name="mild_dim",
        shift_config=shift_config,
        image_size=(64, 64),
    )

    clean_raw = ds_clean[0]["raw_image"]
    shifted_raw = ds_shifted[0]["raw_image"]

    assert clean_raw.shape == shifted_raw.shape
    # Under dimming, mean pixel intensity of shifted image should be lower
    assert shifted_raw.mean() < clean_raw.mean()
