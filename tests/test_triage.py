"""Tests for OmniInspect-AI 3-way triage and risk-coverage Selective Classification (Prompt 7).

Acceptance Criterion:
- With review rate set to 0 (enable_review=False), decisions match Prompt 6 decisions.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.fusion import get_all_fusion_methods
from src.triage import (
    TriageDecision,
    TriagePolicy,
    compute_risk_coverage_curve,
    compute_triage_metrics,
)


# ---------------------------------------------------------------------------
# Synthetic Dataset Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_triage_data() -> pd.DataFrame:
    """Generate synthetic disjoint val and test rows with all triage fields."""
    rng = np.random.default_rng(123)
    rows = []

    # 20 val images (8 good, 12 defective)
    val_images = [f"val_img_{i:03d}.png" for i in range(20)]
    # 30 test images (12 good, 10 known defect, 8 unknown defect)
    test_images = [f"test_img_{i:03d}.png" for i in range(30)]

    # Build val rows
    for img_id in val_images:
        num = int(img_id.split("_")[2].split(".")[0])
        is_defect = num >= 8
        label = "defective" if is_defect else "good"
        rows.append({
            "image_id": img_id,
            "split": "val",
            "category": "bottle",
            "shift_level": 0,
            "shift_name": "clean",
            "label": label,
            "novelty": "known" if is_defect else "good",
            "defect_type": "broken_large" if is_defect else "good",
            "pc_knn_dist_to_normal": float(rng.uniform(0.02, 0.05) if not is_defect else rng.uniform(0.1, 0.3)),
            "yolo_max_conf": float(rng.uniform(0.7, 0.95) if is_defect else rng.uniform(0.0, 0.15)),
            "yolo_num_boxes": 1.0 if is_defect else 0.0,
            "yolo_total_box_area": 0.05 if is_defect else 0.0,
            "yolo_top_class": 0.0 if is_defect else -1.0,
            "pc_score_raw": float(rng.uniform(0.3, 0.8) if is_defect else rng.uniform(0.1, 0.14)),
            "pc_score_zscore": float(rng.uniform(5.0, 15.0) if is_defect else rng.uniform(-1.0, 1.0)),
            "pc_map_area_above_thr": 0.08 if is_defect else 0.01,
            "agree_iou": 0.4 if is_defect else 0.0,
            "cond_mean_brightness": 0.5,
            "cond_contrast": 0.2,
            "cond_blur_laplacian_var": 100.0,
            "cond_lr_brightness_diff": 0.01,
            "cond_tb_brightness_diff": 0.01,
        })

    # Build test rows
    for img_id in test_images:
        num = int(img_id.split("_")[2].split(".")[0])
        if num < 12:
            label = "good"
            novelty = "good"
            is_defect = False
        elif num < 22:
            label = "defective"
            novelty = "known"
            is_defect = True
        else:
            label = "defective"
            novelty = "unknown"
            is_defect = True

        rows.append({
            "image_id": img_id,
            "split": "test",
            "category": "bottle",
            "shift_level": 0,
            "shift_name": "clean",
            "label": label,
            "novelty": novelty,
            "defect_type": "broken_large" if is_defect else "good",
            "pc_knn_dist_to_normal": float(rng.uniform(0.02, 0.05) if not is_defect else rng.uniform(0.1, 0.3)),
            "yolo_max_conf": float(rng.uniform(0.7, 0.95) if novelty == "known" else rng.uniform(0.0, 0.15)),
            "yolo_num_boxes": 1.0 if novelty == "known" else 0.0,
            "yolo_total_box_area": 0.05 if novelty == "known" else 0.0,
            "yolo_top_class": 0.0 if novelty == "known" else -1.0,
            "pc_score_raw": float(rng.uniform(0.3, 0.8) if is_defect else rng.uniform(0.1, 0.14)),
            "pc_score_zscore": float(rng.uniform(5.0, 15.0) if is_defect else rng.uniform(-1.0, 1.0)),
            "pc_map_area_above_thr": 0.08 if is_defect else 0.01,
            "agree_iou": 0.4 if is_defect else 0.0,
            "cond_mean_brightness": 0.5,
            "cond_contrast": 0.2,
            "cond_blur_laplacian_var": 100.0,
            "cond_lr_brightness_diff": 0.01,
            "cond_tb_brightness_diff": 0.01,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ACCEPTANCE TEST: Review Rate = 0 Matches Prompt 6 Decisions
# ---------------------------------------------------------------------------

class TestAcceptanceZeroReviewRateMatch:
    """Acceptance: with the review rate set to 0, results match Prompt 6 decisions."""

    def test_synthetic_data_acceptance_match(self, synthetic_triage_data):
        val_df = synthetic_triage_data[synthetic_triage_data["split"] == "val"]
        test_df = synthetic_triage_data[synthetic_triage_data["split"] == "test"]

        methods = get_all_fusion_methods(seed=42)
        for name, method in methods.items():
            method.fit(val_df)
            tau = method.calibrate_operating_point(val_df)
            prompt6_decisions = method.predict_binary(test_df)

            scores = method.predict_score(test_df)
            policy = TriagePolicy(operating_threshold=tau)
            policy.calibrate(val_df, method.predict_score(val_df), operating_threshold=tau)

            # Review rate forced to 0
            triage_decisions = policy.predict(scores, enable_review=False)
            triage_binary = np.where(triage_decisions == "REJECT", 1, 0)

            assert np.array_equal(prompt6_decisions, triage_binary), (
                f"Mismatch for method '{name}'! With review rate=0, "
                f"Triage decisions must be identical to Prompt 6."
            )

    def test_real_feature_table_acceptance_match(self):
        parquet_path = _REPO_ROOT / "results" / "feature_table_bottle_seed42.parquet"
        if not parquet_path.exists():
            pytest.skip("feature_table_bottle_seed42.parquet not found — run scripts/build_feature_table.py first")

        import pyarrow.parquet as pq
        df = pq.read_table(str(parquet_path)).to_pandas()
        val_df = df[df["split"] == "val"]
        val_clean = val_df[val_df["shift_level"] == 0]
        test_df = df[df["split"] == "test"]

        methods = get_all_fusion_methods(seed=42)
        for name, method in methods.items():
            method.fit(val_df)
            tau = method.calibrate_operating_point(val_clean)
            prompt6_decisions = method.predict_binary(test_df)

            scores = method.predict_score(test_df)
            policy = TriagePolicy(operating_threshold=tau)
            policy.calibrate(val_df, method.predict_score(val_df), operating_threshold=tau)

            triage_decisions = policy.predict(scores, enable_review=False)
            triage_binary = np.where(triage_decisions == "REJECT", 1, 0)

            assert np.array_equal(prompt6_decisions, triage_binary), (
                f"Real parquet mismatch for '{name}' with review_rate=0!"
            )


# ---------------------------------------------------------------------------
# Unit Tests: Calibration Constraints & Rules
# ---------------------------------------------------------------------------

class TestTriagePolicyCalibration:
    def test_t_low_defect_rate_constraint(self, synthetic_triage_data):
        val_df = synthetic_triage_data[synthetic_triage_data["split"] == "val"]
        y_val = (val_df["label"] == "defective").astype(int).values
        scores = val_df["pc_score_raw"].values

        policy = TriagePolicy(max_accepted_defect_rate=0.02, operating_threshold=0.3)
        policy.calibrate(val_df, scores, operating_threshold=0.3)

        # Assert defect rate in accepted <= 2%
        acc_mask = scores < policy.t_low
        if acc_mask.sum() > 0:
            defect_rate = float(np.mean(y_val[acc_mask]))
            assert defect_rate <= 0.02, f"Accepted defect rate {defect_rate} > 0.02"

    def test_t_high_precision_constraint(self, synthetic_triage_data):
        val_df = synthetic_triage_data[synthetic_triage_data["split"] == "val"]
        y_val = (val_df["label"] == "defective").astype(int).values
        scores = val_df["pc_score_raw"].values

        policy = TriagePolicy(min_rejected_precision=0.90, operating_threshold=0.3)
        policy.calibrate(val_df, scores, operating_threshold=0.3)

        # Assert precision in rejected >= 90%
        rej_mask = scores >= policy.t_high
        if rej_mask.sum() > 0:
            precision = float(np.mean(y_val[rej_mask]))
            assert precision >= 0.90, f"Rejected precision {precision} < 0.90"

    def test_embedding_cutoff_forces_review(self, synthetic_triage_data):
        val_df = synthetic_triage_data[synthetic_triage_data["split"] == "val"]
        scores = val_df["pc_score_raw"].values

        policy = TriagePolicy(embedding_cutoff_percentile=95.0, operating_threshold=0.3)
        policy.calibrate(val_df, scores, operating_threshold=0.3)

        # Construct a test case with extreme score (would be ACCEPT) but high embedding distance
        test_scores = np.array([0.01, 0.99])
        # First sample has high embedding distance > cutoff
        test_dists = np.array([policy.embedding_cutoff + 1.0, policy.embedding_cutoff - 0.01])

        decisions = policy.predict(test_scores, test_dists, enable_review=True)
        assert decisions[0] == "REVIEW", "OOD embedding distance must force REVIEW!"
        assert decisions[1] == "REJECT"

    def test_ordering_t_low_tau_t_high(self, synthetic_triage_data):
        val_df = synthetic_triage_data[synthetic_triage_data["split"] == "val"]
        scores = val_df["pc_score_raw"].values

        policy = TriagePolicy(operating_threshold=0.25)
        policy.calibrate(val_df, scores, operating_threshold=0.25)

        assert policy.t_low <= policy.operating_threshold <= policy.t_high


# ---------------------------------------------------------------------------
# Unit Tests: Metrics & Risk-Coverage Curves
# ---------------------------------------------------------------------------

class TestTriageMetrics:
    def test_compute_triage_metrics_correctness(self):
        y_true = np.array([0, 0, 1, 1, 1])
        decisions = np.array(["ACCEPT", "ACCEPT", "REJECT", "REJECT", "REVIEW"])
        novelty = np.array(["good", "good", "known", "unknown", "unknown"])

        metrics = compute_triage_metrics(y_true, decisions, novelty)

        # Total 5 items, 1 reviewed -> review rate = 0.20
        assert metrics["review_rate"] == 0.20
        assert metrics["coverage"] == 0.80

        # Accepted: items 0, 1 (both y=0) -> 0 missed defects
        assert metrics["missed_defects_count"] == 0
        assert metrics["missed_defects_rate"] == 0.0

        # Rejected: items 2, 3 (both y=1) -> 0 false rejects
        assert metrics["false_rejects_count"] == 0
        assert metrics["false_rejects_rate"] == 0.0

        # Unknown: items 3 (REJECT) and 4 (REVIEW) -> 1 rejected, 2 caught
        assert metrics["unknown_defect_recall_rej"] == 0.50
        assert metrics["unknown_defect_recall_caught"] == 1.00

    def test_risk_coverage_curve(self):
        scores = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        y_true = np.array([0, 0, 0, 1, 1, 1])

        rc = compute_risk_coverage_curve(scores, y_true, operating_threshold=0.5, num_points=10)
        assert "coverages" in rc
        assert "risks" in rc
        assert "aurc" in rc

        assert len(rc["coverages"]) == 10
        assert len(rc["risks"]) == 10
        assert 0.0 <= rc["aurc"] <= 1.0

        for cov, r in zip(rc["coverages"], rc["risks"]):
            assert 0.0 <= cov <= 1.0
            assert 0.0 <= r <= 1.0

