"""Unit tests for MVTecSplitDataset loader and split integrity enforcement."""

import json
from pathlib import Path

import pytest
import torch

from src.data.dataset import MVTecSplitDataset, verify_split_integrity


def test_split_integrity_validation():
    """Verify that split hash check passes on valid split and fails on modified file."""
    split_path = Path("splits/bottle_seed42.json")
    if not split_path.exists():
        pytest.skip("splits/bottle_seed42.json not yet generated")

    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert verify_split_integrity(data) is True

    tampered = dict(data)
    tampered["patchcore_fit"] = tampered["patchcore_fit"][:-1]
    assert verify_split_integrity(tampered) is False


def test_dataset_loading_modes():
    """Verify that calib, feedback, patchcore_fit, val, and test partitions load properly."""
    split_path = Path("splits/bottle_seed42.json")
    if not split_path.exists():
        pytest.skip("splits/bottle_seed42.json not yet generated")

    calib_ds = MVTecSplitDataset(category="bottle", split_type="calib", seed=42, image_size=(64, 64))
    assert len(calib_ds) == 50

    feedback_ds = MVTecSplitDataset(category="bottle", split_type="feedback", seed=42, image_size=(64, 64))
    assert len(feedback_ds) == 30

    train_ds = MVTecSplitDataset(category="bottle", split_type="patchcore_fit", seed=42, image_size=(128, 128))
    assert len(train_ds) > 0
    item = train_ds[0]
    assert "image" in item
    assert "label" in item
    assert item["label"] == 0
    assert item["novelty"] == "normal"
    assert item["image"].shape == (3, 128, 128)
    assert isinstance(item["image"], torch.Tensor)

    test_ds = MVTecSplitDataset(category="bottle", split_type="test", seed=42, image_size=(128, 128))
    assert len(test_ds) > 0
    labels = {test_ds[i]["label"] for i in range(len(test_ds))}
    assert 0 in labels and 1 in labels

    yolo_ds = MVTecSplitDataset(category="bottle", split_type="yolo_train", seed=42, image_size=(128, 128))
    assert len(yolo_ds) > 0


def test_dataset_shift_transform():
    """Verify that illumination shift transforms are applied when requested."""
    split_path = Path("splits/bottle_seed42.json")
    if not split_path.exists():
        pytest.skip("splits/bottle_seed42.json not yet generated")

    shift_config = {
        "mild_dim": {
            "brightness_factor": 0.5,
            "contrast_factor": 0.8,
            "gamma": 0.7,
            "color_temp_kelvin": 6500.0,
        }
    }
    ds_clean = MVTecSplitDataset(category="bottle", split_type="patchcore_fit", seed=42, shift_name="clean", image_size=(64, 64))
    ds_shifted = MVTecSplitDataset(
        category="bottle",
        split_type="patchcore_fit",
        seed=42,
        shift_name="mild_dim",
        shift_config=shift_config,
        image_size=(64, 64),
    )

    clean_raw = ds_clean[0]["raw_image"]
    shifted_raw = ds_shifted[0]["raw_image"]

    assert clean_raw.shape == shifted_raw.shape
    assert shifted_raw.mean() < clean_raw.mean()
