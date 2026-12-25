"""Tests for OmniInspect-AI multimodal fusion suite (Prompt 6).

Validates all 8 fusion methods:
- YOLO-only
- PatchCore-only (threshold at 95th percentile of clean normal_val scores)
- OR rule
- Max of z-scores
- Average of z-scores
- Logistic Regression (branch features only)
- Logistic Regression (branch + condition features)
- HistGradientBoosting (branch + condition features)

Acceptance Criterion:
- A test explicitly asserts that the training rows (val) and evaluation rows (test) are strictly disjoint.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.fusion import (
    ALL_FEATURES,
    BRANCH_FEATURES,
    CONDITION_FEATURES,
    AverageZScoreFusion,
    HistGradientBoostingFusion,
    LogisticRegressionBranchConditionFusion,
    LogisticRegressionBranchFusion,
    MaxZScoreFusion,
    ORRuleFusion,
    PatchCoreOnlyFusion,
    YOLOOnlyFusion,
    evaluate_fusion_suite,
    get_all_fusion_methods,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_val_test_data() -> pd.DataFrame:
    """Generate synthetic disjoint val and test rows with all 25 parquet columns."""
    rng = np.random.default_rng(42)
    rows = []

    # 10 val images (4 good, 6 defective)
    val_images = [f"val_img_{i:03d}.png" for i in range(10)]
    # 20 test images (8 good, 12 defective)
    test_images = [f"test_img_{i:03d}.png" for i in range(20)]

    shifts = ["brightness", "contrast"]
    levels = [0, 1]

    # Build val rows
    for img_id in val_images:
        num = int(img_id.split("_")[2].split(".")[0])
        is_defect = num >= 4
        label = "defective" if is_defect else "good"
        for s_name in shifts:
            for lvl in levels:
                rows.append({
                    "image_id": img_id,
                    "split": "val",
                    "category": "bottle",
                    "seed": 42,
                    "label": label,
                    "defect_type": "broken_large" if is_defect else "good",
                    "novelty": "known" if is_defect else "good",
                    "shift_name": s_name,
                    "shift_level": lvl,
                    "cond_mean_brightness": 0.5 + 0.1 * lvl,
                    "cond_contrast": 0.2,
                    "cond_blur_laplacian_var": 100.0,
                    "cond_lr_brightness_diff": 0.01,
                    "cond_tb_brightness_diff": 0.01,
                    "yolo_max_conf": float(rng.uniform(0.6, 0.95) if is_defect else rng.uniform(0.0, 0.2)),
                    "yolo_num_boxes": 1.0 if is_defect else 0.0,
                    "yolo_total_box_area": 0.05 if is_defect else 0.0,
                    "yolo_top_class": 0.0 if is_defect else -1.0,
                    "pc_score_raw": float(rng.uniform(0.3, 0.8) if is_defect else rng.uniform(0.1, 0.15)),
                    "pc_score_zscore": float(rng.uniform(5.0, 15.0) if is_defect else rng.uniform(-1.0, 1.0)),
                    "pc_map_area_above_thr": 0.08 if is_defect else 0.01,
                    "pc_knn_dist_to_normal": 0.5 if is_defect else 0.1,
                    "agree_iou": 0.4 if is_defect else 0.0,
                    "agree_yolo_in_map": 0.5 if is_defect else 0.0,
                    "agree_map_in_yolo": 0.3 if is_defect else 0.0,
                })

    # Build test rows
    for img_id in test_images:
        num = int(img_id.split("_")[2].split(".")[0])
        is_defect = num >= 8
        label = "defective" if is_defect else "good"
        for s_name in shifts:
            for lvl in levels:
                rows.append({
                    "image_id": img_id,
                    "split": "test",
                    "category": "bottle",
                    "seed": 42,
                    "label": label,
                    "defect_type": "broken_large" if is_defect else "good",
                    "novelty": "known" if is_defect else "good",
                    "shift_name": s_name,
                    "shift_level": lvl,
                    "cond_mean_brightness": 0.5 + 0.1 * lvl,
                    "cond_contrast": 0.2,
                    "cond_blur_laplacian_var": 100.0,
                    "cond_lr_brightness_diff": 0.01,
                    "cond_tb_brightness_diff": 0.01,
                    "yolo_max_conf": float(rng.uniform(0.6, 0.95) if is_defect else rng.uniform(0.0, 0.2)),
                    "yolo_num_boxes": 1.0 if is_defect else 0.0,
                    "yolo_total_box_area": 0.05 if is_defect else 0.0,
                    "yolo_top_class": 0.0 if is_defect else -1.0,
                    "pc_score_raw": float(rng.uniform(0.3, 0.8) if is_defect else rng.uniform(0.1, 0.15)),
                    "pc_score_zscore": float(rng.uniform(5.0, 15.0) if is_defect else rng.uniform(-1.0, 1.0)),
                    "pc_map_area_above_thr": 0.08 if is_defect else 0.01,
                    "pc_knn_dist_to_normal": 0.5 if is_defect else 0.1,
                    "agree_iou": 0.4 if is_defect else 0.0,
                    "agree_yolo_in_map": 0.5 if is_defect else 0.0,
                    "agree_map_in_yolo": 0.3 if is_defect else 0.0,
                })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ACCEPTANCE TEST: Disjoint Training and Evaluation Partitions
# ---------------------------------------------------------------------------

class TestAcceptanceDisjointness:
    """Acceptance: a test asserts the training rows and evaluation rows are disjoint."""

    def test_synthetic_data_disjointness(self, synthetic_val_test_data):
        """Verify strict zero-leakage disjointness on synthetic dataset."""
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        # 1. Assert row index disjointness
        assert set(val_df.index).isdisjoint(set(test_df.index)), "Row index overlap!"

        # 2. Assert unique image ID disjointness
        val_images = set(val_df["image_id"].unique())
        test_images = set(test_df["image_id"].unique())
        assert val_images.isdisjoint(test_images), (
            f"Image ID leakage detected! Overlapping images: {val_images & test_images}"
        )
        assert len(val_images) > 0 and len(test_images) > 0

    def test_feature_table_parquet_disjointness(self):
        """Verify strict zero-leakage disjointness per (category, seed) on built parquets."""
        per_files = sorted((_REPO_ROOT / "results").glob("feature_table_*_seed*.parquet"))
        if not per_files:
            pytest.skip("Per-combo feature_table parquets not found — run scripts/build_feature_table.py first")

        import pyarrow.parquet as pq
        for pq_path in per_files:
            df = pq.read_table(str(pq_path)).to_pandas()
            val_df = df[df["split"] == "val"]
            test_df = df[df["split"] == "test"]
            val_images = set(val_df["image_id"].unique())
            test_images = set(test_df["image_id"].unique())
            assert val_images.isdisjoint(test_images), (
                f"{pq_path.name} has data leakage! Overlap: {val_images & test_images}"
            )
            assert set(val_df.index).isdisjoint(set(test_df.index))
            assert len(val_df) > 0 and len(test_df) > 0


# ---------------------------------------------------------------------------
# Unit Tests: Individual Fusion Methods
# ---------------------------------------------------------------------------

class TestFusionMethods:
    def test_yolo_only_fusion(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        fuser = YOLOOnlyFusion()
        fuser.fit(val_df)
        tau = fuser.calibrate_operating_point(clean_val)
        assert 0.0 <= tau <= 1.0

        scores = fuser.predict_score(test_df)
        assert len(scores) == len(test_df)
        assert np.all((scores >= 0.0) & (scores <= 1.0))

        metrics = fuser.evaluate(test_df)
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

    def test_patchcore_only_fusion_threshold(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        fuser = PatchCoreOnlyFusion()
        fuser.fit(val_df)
        tau = fuser.calibrate_operating_point(clean_val)

        # Check that tau matches 95th percentile of good samples in clean val
        good_scores = clean_val.loc[clean_val["label"] == "good", "pc_score_raw"].values
        expected_tau = float(np.percentile(good_scores, 95.0))
        assert abs(tau - expected_tau) < 1e-5

        metrics = fuser.evaluate(test_df)
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

    def test_or_rule_fusion(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        fuser = ORRuleFusion()
        fuser.fit(val_df)
        fuser.calibrate_operating_point(clean_val)

        preds_binary = fuser.predict_binary(test_df)
        assert set(np.unique(preds_binary)).issubset({0, 1})

        metrics = fuser.evaluate(test_df)
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

    def test_max_and_average_zscore_fusion(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        for FuserCls in [MaxZScoreFusion, AverageZScoreFusion]:
            fuser = FuserCls()
            fuser.fit(val_df)
            fuser.calibrate_operating_point(clean_val)

            scores = fuser.predict_score(test_df)
            assert len(scores) == len(test_df)
            metrics = fuser.evaluate(test_df)
            assert 0.0 <= metrics["auroc"] <= 1.0
            assert 0.0 <= metrics["f1"] <= 1.0

    def test_logistic_regression_branch_fusion(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        fuser = LogisticRegressionBranchFusion(seed=42)
        fuser.fit(val_df)
        fuser.calibrate_operating_point(clean_val)

        scores = fuser.predict_score(test_df)
        assert np.all((scores >= 0.0) & (scores <= 1.0))
        metrics = fuser.evaluate(test_df)
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

    def test_logistic_regression_branch_condition_fusion(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        fuser = LogisticRegressionBranchConditionFusion(seed=42)
        fuser.fit(val_df)
        fuser.calibrate_operating_point(clean_val)

        scores = fuser.predict_score(test_df)
        assert np.all((scores >= 0.0) & (scores <= 1.0))
        metrics = fuser.evaluate(test_df)
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

    def test_hist_gradient_boosting_fusion(self, synthetic_val_test_data):
        val_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "val"]
        clean_val = val_df[val_df["shift_level"] == 0]
        test_df = synthetic_val_test_data[synthetic_val_test_data["split"] == "test"]

        fuser = HistGradientBoostingFusion(seed=42)
        fuser.fit(val_df)
        fuser.calibrate_operating_point(clean_val)

        scores = fuser.predict_score(test_df)
        assert np.all((scores >= 0.0) & (scores <= 1.0))
        metrics = fuser.evaluate(test_df)
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0


# ---------------------------------------------------------------------------
# Integration Tests: Evaluation Suite
# ---------------------------------------------------------------------------

class TestEvaluateFusionSuite:
    def test_evaluate_fusion_suite_structure(self, synthetic_val_test_data):
        results = evaluate_fusion_suite(synthetic_val_test_data, seed=42)

        expected_methods = {
            "yolo_only",
            "patchcore_only",
            "or_rule",
            "max_zscore",
            "average_zscore",
            "logistic_regression_branch",
            "logistic_regression_branch_condition",
            "hist_gradient_boosting",
        }

        assert set(results["operating_points"].keys()) == expected_methods
        assert set(results["clean_results"].keys()) == expected_methods
        assert set(results["shift_results"].keys()) == expected_methods

        # Check clean metrics format
        for m_name in expected_methods:
            res = results["clean_results"][m_name]
            assert "auroc" in res
            assert "f1" in res
            assert "precision" in res
            assert "recall" in res
            assert "threshold" in res
            assert 0.0 <= res["auroc"] <= 1.0
            assert 0.0 <= res["f1"] <= 1.0

        # Check shift results format
        for m_name in expected_methods:
            s_res = results["shift_results"][m_name]
            assert "brightness" in s_res
            assert "contrast" in s_res
            for lvl in [0, 1]:
                assert lvl in s_res["brightness"]
                assert "f1" in s_res["brightness"][lvl]
