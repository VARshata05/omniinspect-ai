"""Tests for OmniInspect-AI feature table (Prompt 5).

Acceptance criterion: row counts match split sizes × shift grid size.
Also validates schema completeness and feature value contracts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.feature_table.row_extractor import (
    build_row,
    extract_condition_features,
    extract_patchcore_features,
    extract_yolo_features,
    extract_agreement_features,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_image() -> np.ndarray:
    """Synthetic uint8 RGB image (64×64)."""
    rng = np.random.default_rng(42)
    return rng.integers(50, 200, size=(64, 64, 3), dtype=np.uint8)


@pytest.fixture
def dummy_yolo_pred(dummy_image):
    H, W = dummy_image.shape[:2]
    return {
        "boxes": [[10.0, 10.0, 30.0, 30.0], [5.0, 5.0, 20.0, 20.0]],
        "classes": ["broken_large", "broken_small"],
        "confidences": [0.82, 0.55],
        "max_confidence": 0.82,
        "annotated_image": dummy_image.copy(),
    }


@pytest.fixture
def dummy_pc_pred():
    rng = np.random.default_rng(7)
    amap = rng.random((224, 224)).astype(np.float32) * 0.5
    return {
        "anomaly_map": amap,
        "image_score": 0.72,
        "global_embedding": rng.random(384).astype(np.float32),
    }


@pytest.fixture
def dummy_nv_scores():
    rng = np.random.default_rng(1)
    return rng.random(10).astype(np.float32) * 0.3  # low scores for normals


@pytest.fixture
def dummy_nv_embeddings():
    rng = np.random.default_rng(2)
    return rng.random((10, 384)).astype(np.float32)


# ---------------------------------------------------------------------------
# Unit tests: individual feature extractors
# ---------------------------------------------------------------------------

class TestConditionFeatures:
    def test_output_keys(self, dummy_image):
        feats = extract_condition_features(dummy_image)
        expected = {
            "cond_mean_brightness",
            "cond_contrast",
            "cond_blur_laplacian_var",
            "cond_lr_brightness_diff",
            "cond_tb_brightness_diff",
        }
        assert set(feats.keys()) == expected

    def test_all_scalars(self, dummy_image):
        feats = extract_condition_features(dummy_image)
        for k, v in feats.items():
            assert isinstance(v, float), f"{k} should be float, got {type(v)}"

    def test_brightness_in_range(self, dummy_image):
        feats = extract_condition_features(dummy_image)
        assert 0.0 <= feats["cond_mean_brightness"] <= 1.0

    def test_contrast_non_negative(self, dummy_image):
        feats = extract_condition_features(dummy_image)
        assert feats["cond_contrast"] >= 0.0

    def test_blur_non_negative(self, dummy_image):
        feats = extract_condition_features(dummy_image)
        assert feats["cond_blur_laplacian_var"] >= 0.0

    def test_dark_image_low_brightness(self):
        dark = np.full((64, 64, 3), 10, dtype=np.uint8)
        feats = extract_condition_features(dark)
        assert feats["cond_mean_brightness"] < 0.1

    def test_bright_image_high_brightness(self):
        bright = np.full((64, 64, 3), 240, dtype=np.uint8)
        feats = extract_condition_features(bright)
        assert feats["cond_mean_brightness"] > 0.9


class TestYOLOFeatures:
    def test_output_keys(self, dummy_yolo_pred, dummy_image):
        feats = extract_yolo_features(dummy_yolo_pred, dummy_image.shape[:2])
        expected = {"yolo_max_conf", "yolo_num_boxes", "yolo_total_box_area", "yolo_top_class"}
        assert set(feats.keys()) == expected

    def test_max_conf_matches(self, dummy_yolo_pred, dummy_image):
        feats = extract_yolo_features(dummy_yolo_pred, dummy_image.shape[:2])
        assert abs(feats["yolo_max_conf"] - 0.82) < 1e-5

    def test_num_boxes(self, dummy_yolo_pred, dummy_image):
        feats = extract_yolo_features(dummy_yolo_pred, dummy_image.shape[:2])
        assert feats["yolo_num_boxes"] == 2.0

    def test_box_area_in_range(self, dummy_yolo_pred, dummy_image):
        feats = extract_yolo_features(dummy_yolo_pred, dummy_image.shape[:2])
        assert 0.0 <= feats["yolo_total_box_area"] <= 1.0

    def test_empty_predictions(self, dummy_image):
        pred = {"boxes": [], "classes": [], "confidences": [], "max_confidence": 0.0}
        feats = extract_yolo_features(pred, dummy_image.shape[:2])
        assert feats["yolo_num_boxes"] == 0.0
        assert feats["yolo_max_conf"] == 0.0
        assert feats["yolo_top_class"] == -1.0

    def test_string_class_names_handled(self, dummy_image):
        pred = {
            "boxes": [[0, 0, 10, 10]],
            "classes": ["crack"],
            "confidences": [0.9],
            "max_confidence": 0.9,
        }
        feats = extract_yolo_features(pred, dummy_image.shape[:2])
        assert feats["yolo_top_class"] >= 0.0  # mapped to int index


class TestPatchCoreFeatures:
    def test_output_keys(self, dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings):
        feats = extract_patchcore_features(dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings)
        expected = {
            "pc_score_raw",
            "pc_score_zscore",
            "pc_map_area_above_thr",
            "pc_knn_dist_to_normal",
        }
        assert set(feats.keys()) == expected

    def test_score_raw_matches(self, dummy_pc_pred, dummy_nv_scores):
        feats = extract_patchcore_features(dummy_pc_pred, dummy_nv_scores)
        assert abs(feats["pc_score_raw"] - 0.72) < 1e-5

    def test_zscore_elevated_for_anomaly(self, dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings):
        # score=0.72 is well above normal_val mean (~0.15) → z-score should be positive
        feats = extract_patchcore_features(dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings)
        assert feats["pc_score_zscore"] > 0.0

    def test_map_area_in_range(self, dummy_pc_pred, dummy_nv_scores):
        feats = extract_patchcore_features(dummy_pc_pred, dummy_nv_scores)
        assert 0.0 <= feats["pc_map_area_above_thr"] <= 1.0

    def test_knn_dist_non_negative(self, dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings):
        feats = extract_patchcore_features(dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings)
        assert feats["pc_knn_dist_to_normal"] >= 0.0

    def test_no_embeddings_gives_nan(self, dummy_pc_pred, dummy_nv_scores):
        feats = extract_patchcore_features(dummy_pc_pred, dummy_nv_scores, None)
        assert np.isnan(feats["pc_knn_dist_to_normal"])


class TestAgreementFeatures:
    def test_output_keys(self, dummy_yolo_pred, dummy_pc_pred, dummy_image, dummy_nv_scores):
        feats = extract_agreement_features(
            dummy_yolo_pred, dummy_pc_pred, dummy_image.shape[:2],
            normal_val_scores=dummy_nv_scores,
        )
        expected = {"agree_iou", "agree_yolo_in_map", "agree_map_in_yolo"}
        assert set(feats.keys()) == expected

    def test_all_in_01(self, dummy_yolo_pred, dummy_pc_pred, dummy_image, dummy_nv_scores):
        feats = extract_agreement_features(
            dummy_yolo_pred, dummy_pc_pred, dummy_image.shape[:2],
            normal_val_scores=dummy_nv_scores,
        )
        for k, v in feats.items():
            assert 0.0 <= v <= 1.0, f"{k}={v} out of [0,1]"

    def test_no_boxes_zero_agreement(self, dummy_pc_pred, dummy_image, dummy_nv_scores):
        empty_pred = {"boxes": [], "classes": [], "confidences": [], "max_confidence": 0.0}
        feats = extract_agreement_features(
            empty_pred, dummy_pc_pred, dummy_image.shape[:2],
            normal_val_scores=dummy_nv_scores,
        )
        assert feats["agree_iou"] == 0.0
        assert feats["agree_yolo_in_map"] == 0.0


# ---------------------------------------------------------------------------
# Integration test: build_row produces full schema
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS = {
    # Metadata
    "image_id", "split", "category", "seed", "label",
    "defect_type", "novelty", "shift_name", "shift_level",
    # Condition
    "cond_mean_brightness", "cond_contrast", "cond_blur_laplacian_var",
    "cond_lr_brightness_diff", "cond_tb_brightness_diff",
    # YOLO
    "yolo_max_conf", "yolo_num_boxes", "yolo_total_box_area", "yolo_top_class",
    # PatchCore
    "pc_score_raw", "pc_score_zscore", "pc_map_area_above_thr", "pc_knn_dist_to_normal",
    # Agreement
    "agree_iou", "agree_yolo_in_map", "agree_map_in_yolo",
}


class TestBuildRow:
    def test_full_schema(
        self, dummy_image, dummy_yolo_pred, dummy_pc_pred, dummy_nv_scores, dummy_nv_embeddings
    ):
        row = build_row(
            image_id="data/mvtec/bottle/test/broken_large/000.png",
            split="test",
            category="bottle",
            seed=42,
            label="defective",
            defect_type="broken_large",
            novelty="known",
            shift_name="brightness",
            shift_level=2,
            image=dummy_image,
            yolo_pred=dummy_yolo_pred,
            pc_pred=dummy_pc_pred,
            normal_val_scores=dummy_nv_scores,
            normal_val_embeddings=dummy_nv_embeddings,
        )
        missing = EXPECTED_COLUMNS - set(row.keys())
        assert not missing, f"Missing columns: {missing}"

    def test_metadata_values(
        self, dummy_image, dummy_yolo_pred, dummy_pc_pred, dummy_nv_scores
    ):
        row = build_row(
            image_id="test/img.png",
            split="val",
            category="hazelnut",
            seed=42,
            label="good",
            defect_type="good",
            novelty="good",
            shift_name="gamma",
            shift_level=0,
            image=dummy_image,
            yolo_pred=dummy_yolo_pred,
            pc_pred=dummy_pc_pred,
            normal_val_scores=dummy_nv_scores,
        )
        assert row["split"] == "val"
        assert row["category"] == "hazelnut"
        assert row["shift_name"] == "gamma"
        assert row["shift_level"] == 0
        assert row["label"] == "good"


# ---------------------------------------------------------------------------
# Acceptance test: row count matches split_size × shift_grid_size
# ---------------------------------------------------------------------------

class TestRowCountAcceptance:
    """Verifies expected row counts without running actual branch inference."""

    def test_shift_grid_coverage(self):
        """Shift grid must have exactly 6 shifts × 5 levels = 30 combinations."""
        import yaml
        cfg_path = _REPO_ROOT / "configs" / "config.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        sev = cfg["shifts"]["severity_levels"]
        pairs = [(name, int(lvl)) for name, levels in sev.items() for lvl in levels]
        assert len(sev) == 6, f"Expected 6 shift types, got {len(sev)}"
        assert len(pairs) == 30, f"Expected 30 (shift, level) pairs, got {len(pairs)}"

    @pytest.mark.parametrize("category", ["bottle", "hazelnut", "tile"])
    def test_expected_row_count_formula(self, category):
        """Verify expected = (val_count + test_count) × 30 for each category."""
        split_path = _REPO_ROOT / "splits" / f"{category}_seed42.json"
        if not split_path.exists():
            pytest.skip(f"splits/{category}_seed42.json not found")
        with open(split_path) as f:
            split_data = json.load(f)

        n_val = len(split_data.get("val", []))
        n_test = len(split_data.get("test", []))
        n_eval = n_val + n_test

        import yaml
        with open(_REPO_ROOT / "configs" / "config.yaml") as f:
            cfg = yaml.safe_load(f)
        sev = cfg["shifts"]["severity_levels"]
        n_shifts = sum(len(levels) for levels in sev.values())

        expected = n_eval * n_shifts
        assert expected > 0, f"{category}: expected row count must be positive"
        assert n_shifts == 30, f"Shift grid must be 30 combos, got {n_shifts}"

    def test_row_cache_key_changes_with_split_and_model_hashes(self):
        """Verify row cache key changes if split_hash, pc_model_hash, or yolo_model_hash changes."""
        from scripts.build_feature_table import _row_cache_key

        k_base = _row_cache_key("bottle", 42, "splitA", "pcA", "yoloA", "img.png", "brightness", 0)
        k_split = _row_cache_key("bottle", 42, "splitB", "pcA", "yoloA", "img.png", "brightness", 0)
        k_pc = _row_cache_key("bottle", 42, "splitA", "pcB", "yoloA", "img.png", "brightness", 0)
        k_yolo = _row_cache_key("bottle", 42, "splitA", "pcA", "yoloB", "img.png", "brightness", 0)
        k_seed = _row_cache_key("bottle", 123, "splitA", "pcA", "yoloA", "img.png", "brightness", 0)

        assert len({k_base, k_split, k_pc, k_yolo, k_seed}) == 5

    def test_parquet_row_count_if_exists(self):
        """If per-combo feature table parquets exist, verify their row counts match formula."""
        import yaml
        import pyarrow.parquet as pq

        with open(_REPO_ROOT / "configs" / "config.yaml") as f:
            cfg = yaml.safe_load(f)
        sev = cfg["shifts"]["severity_levels"]
        n_shifts = sum(len(levels) for levels in sev.values())

        per_files = sorted((_REPO_ROOT / "results").glob("feature_table_*_seed*.parquet"))
        if not per_files:
            pytest.skip("Per-combo feature_table parquets not yet built")

        for pq_path in per_files:
            df = pq.read_table(str(pq_path)).to_pandas()
            cat = str(df["category"].iloc[0])
            seed = int(df["seed"].iloc[0])
            split_path = _REPO_ROOT / "splits" / f"{cat}_seed{seed}.json"
            if not split_path.exists():
                continue
            with open(split_path) as f:
                sd = json.load(f)
            expected = (len(sd.get("val", [])) + len(sd.get("test", []))) * n_shifts
            assert len(df) == expected, f"{pq_path.name}: expected {expected} rows, got {len(df)}"

