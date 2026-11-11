"""Unit tests for split generation and leak-free verification."""

import pytest
from pathlib import Path
from scripts.make_splits import load_config, make_splits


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
    assert "clean" in config["shifts"]["levels"]


def test_leak_free_split_generation(tmp_path):
    """Verify that split generation creates strictly disjoint partitions."""
    config_path = "configs/config.yaml"
    # Generate splits using mock data option for bottle
    split_res = make_splits("bottle", config_path=config_path, create_mock_if_missing=True)

    train_set = set(split_res["train_normal"])
    val_set = set(split_res["val_normal"])
    test_good_set = set(split_res["test_normal"])
    known_set = {x["image"] for x in split_res["test_known_defects"]}
    unknown_set = {x["image"] for x in split_res["test_unknown_defects"]}

    # Zero leakage assertions
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_good_set)
    assert val_set.isdisjoint(test_good_set)
    assert known_set.isdisjoint(unknown_set)
    assert "integrity_hash" in split_res

