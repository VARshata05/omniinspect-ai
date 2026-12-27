"""Unit and integration tests for Feature 1: Reviewer Feedback on Heatmaps.

Covers:
1. FeedbackStore round-trip, concurrent/repeated appends, and missing-file handling.
2. 4x4 quadrant splitting, ResNet-18 backbone reuse (no second copy), and feature shapes.
3. Mutual-information feature selection selecting K = floor(sqrt(N)) features.
4. Cold-start guard (< min_samples and single-class fallback).
5. XGBoost multiclass training + stratified 3-fold CV AUC-ROC on simulated data.
6. Recolor correctness (zero out Remove, boost Emphasize, preserve original map).
7. CRITICAL invariant: decisions and fused scores are identical with feedback ON vs OFF.
8. Zero test-split leakage in simulation and training.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts.simulate_feedback import simulate_feedback
from scripts.train_feedback_model import build_feedback_training_data
from src.app.inspector import InspectionPipeline
from src.feedback import (
    FeedbackFeatureExtractor,
    FeedbackModel,
    FeedbackStore,
    build_neighborhood_features,
    load_feedback_config,
    recolor_heatmap,
    select_features_by_mutual_info,
    split_into_quadrant_boxes,
)
from src.patchcore_branch import PatchCore


class TestFeedbackStore:
    """Tests for Parquet persistence and missing-file tolerance."""

    def test_missing_file_returns_empty_dataframe(self, tmp_path: Path):
        store = FeedbackStore(store_path=tmp_path / "missing" / "feedback.parquet")
        df = store.load()
        assert df.empty
        assert list(df.columns) == [
            "image_id",
            "quadrant_idx",
            "row",
            "col",
            "label",
            "timestamp",
            "reviewer_id",
            "split",
            "is_simulated",
        ]

    def test_append_round_trip_and_metadata(self, tmp_path: Path):
        pq_path = tmp_path / "feedback.parquet"
        store = FeedbackStore(store_path=pq_path, grid_size=4)

        n1 = store.append(
            [
                {"image_id": "img_a.png", "quadrant_idx": 0, "label": -1, "reviewer_id": "r1"},
                {"image_id": "img_a.png", "quadrant_idx": 5, "label": 1, "reviewer_id": "r1"},
            ],
            is_simulated=False,
        )
        n2 = store.append(
            [{"image_id": "img_b.png", "row": 2, "col": 3, "label": 0}],
            is_simulated=False,
        )
        assert n1 == 2 and n2 == 1

        loaded = store.load()
        assert len(loaded) == 3
        assert loaded.iloc[0]["label"] == -1
        assert loaded.iloc[1]["label"] == 1
        assert loaded.iloc[2]["quadrant_idx"] == 11
        assert store.get_metadata().get("is_simulated") == "false"

    def test_invalid_label_raises(self, tmp_path: Path):
        store = FeedbackStore(store_path=tmp_path / "bad.parquet")
        with pytest.raises(ValueError, match="Invalid feedback labels"):
            store.append([{"image_id": "x.png", "quadrant_idx": 0, "label": 2}])


class TestFeedbackFeaturesAndMI:
    """Tests for 4x4 grid, backbone reuse, feature shapes, and K = sqrt(N) MI selection."""

    def test_quadrant_splitting_and_neighborhood_shape(self):
        boxes = split_into_quadrant_boxes(224, 224, grid_size=4)
        assert len(boxes) == 16
        assert boxes[0] == (0, 56, 0, 56)
        assert boxes[-1] == (168, 224, 168, 224)

        nbr = build_neighborhood_features(grid_size=4)
        assert nbr.shape == (16, 16)
        # Corner Q(0,0) has 2 neighbors: Q(1,0)=4 and Q(0,1)=1
        assert nbr[0].sum() == 2.0
        assert nbr[0, 1] == 1.0 and nbr[0, 4] == 1.0
        # Center Q(1,1)=5 has 4 neighbors
        assert nbr[5].sum() == 4.0

    def test_extractor_reuses_patchcore_backbone_and_shapes(self):
        pc = PatchCore(backbone_name="resnet18", pretrained=False, cache_dir=None)
        ext = FeedbackFeatureExtractor(backbone=pc.extractor.backbone, grid_size=4, device="cpu")
        # Strictly verify the same ResNet-18 backbone object is reused (no second copy)
        assert ext.backbone is pc.extractor.backbone

        img = np.full((224, 224, 3), 128, dtype=np.uint8)
        amap = np.linspace(0.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
        feats = ext.extract_image_quadrant_features(img, amap)
        # 512 (img avgpool) + 512 (heatmap avgpool) + 16 (neighborhood) = 1040
        assert feats.shape == (16, 1040)
        assert np.isfinite(feats).all()

    def test_mutual_information_selects_sqrt_n_features(self):
        rng = np.random.default_rng(7)
        N = 100
        X = rng.normal(size=(N, 64)).astype(np.float32)
        y = (X[:, 0] > 0).astype(np.int32)
        # Inject strong signal in column 0 and 1
        X[:, 1] = y * 3.0 + rng.normal(scale=0.1, size=N)

        X_sel, idx, scores = select_features_by_mutual_info(X, y, seed=42)
        assert len(idx) == 10  # sqrt(100) = 10
        assert X_sel.shape == (N, 10)
        assert 1 in idx


class TestFeedbackModelAndRecolor:
    """Tests for cold-start guard, XGBoost CV training, and heatmap recoloring."""

    def test_cold_start_guard_below_min_samples_and_single_class(self):
        rng = np.random.default_rng(42)
        X_small = rng.normal(size=(49, 32)).astype(np.float32)
        y_small = rng.choice([-1, 0, 1], size=49).astype(np.int32)

        model = FeedbackModel(min_samples=50, cv_folds=3, seed=42)
        rep = model.fit(X_small, y_small)
        assert rep["is_active"] is False
        assert model.is_active is False
        assert "Cold-start guard" in rep["cold_start_reason"]
        assert np.all(model.predict_quadrants(X_small[:16]) == 0)

        # Single-class guard even with >= min_samples
        X_big = rng.normal(size=(80, 32)).astype(np.float32)
        y_one = np.zeros(80, dtype=np.int32)
        rep_one = model.fit(X_big, y_one)
        assert rep_one["is_active"] is False
        assert model.is_active is False
        assert "1 feedback class" in rep_one["cold_start_reason"]

    def test_training_and_cv_auc_on_simulated_data(self, tmp_path: Path):
        rng = np.random.default_rng(123)
        N = 120
        X = rng.normal(size=(N, 48)).astype(np.float32)
        y = np.array([-1] * 40 + [0] * 40 + [1] * 40, dtype=np.int32)
        X[y == -1, 0] -= 2.5
        X[y == 1, 1] += 2.5

        model = FeedbackModel(min_samples=50, cv_folds=3, seed=42)
        rep = model.fit(X, y)
        assert rep["is_active"] is True
        assert rep["num_selected_features"] == int(np.floor(np.sqrt(N)))
        assert rep["cv_auc_roc"] is not None
        assert rep["cv_auc_roc"] > 0.80

        model_file = tmp_path / "fb.joblib"
        model.save(model_file)
        loaded = FeedbackModel.load(model_file)
        assert loaded.is_active is True
        assert np.array_equal(loaded.predict_quadrants(X[:16]), model.predict_quadrants(X[:16]))

    def test_recolor_suppresses_and_emphasizes_preserving_original(self):
        amap = np.full((224, 224), 0.5, dtype=np.float32)
        amap[0:56, 0:56] = 0.9    # Q(0,0) high false spot -> Remove (-1)
        amap[168:224, 168:224] = 0.6  # Q(3,3) defect -> Emphasize (+1)
        amap_orig_copy = amap.copy()

        labels = [0] * 16
        labels[0] = -1
        labels[15] = 1
        img = np.full((224, 224, 3), 128, dtype=np.uint8)

        adapted, overlay = recolor_heatmap(
            amap, labels, original_image=img, grid_size=4, suppress_factor=0.0, emphasize_factor=1.5
        )
        # Original untouched
        assert np.array_equal(amap, amap_orig_copy)
        # Q(0,0) zeroed to original min (0.5)
        assert np.allclose(adapted[0:56, 0:56], 0.5)
        # Q(3,3) boosted above 0.6
        assert float(adapted[168:224, 168:224].mean()) > 0.6
        assert overlay is not None and overlay.shape == (224, 224, 3)


@pytest.fixture(scope="module")
def pipeline() -> InspectionPipeline:
    pipe = InspectionPipeline(category="bottle")
    yield pipe
    del pipe
    gc.collect()


class TestFeedbackPipelineInvariants:
    """Tests for config defaults, decision-unchanged invariant, and zero leakage."""

    def test_config_defaults_to_disabled(self):
        cfg = load_feedback_config(_REPO_ROOT / "configs" / "config.yaml")
        assert cfg["enabled"] is False
        assert cfg["grid_size"] == 4
        assert cfg["min_samples"] == 50

    def test_decisions_and_scores_identical_with_feedback_on_vs_off(
        self, pipeline: InspectionPipeline
    ):
        """CRITICAL: adapted heatmaps must NEVER alter fused_score or ACCEPT/REJECT/REVIEW."""
        rng = np.random.default_rng(99)
        X = rng.normal(size=(90, 1040)).astype(np.float32)
        y = np.array([-1] * 30 + [0] * 30 + [1] * 30, dtype=np.int32)
        X[y == -1, 0] -= 3.0
        X[y == 1, 1] += 3.0

        active_model = FeedbackModel(min_samples=50, cv_folds=3, seed=42)
        rep = active_model.fit(X, y)
        assert rep["is_active"] is True

        orig_model = pipeline.feedback_model
        try:
            pipeline.feedback_model = active_model

            sample_paths = [
                _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png",
                _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_large" / "000.png",
                _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "contamination" / "000.png",
            ]
            for sp in sample_paths:
                if not sp.exists():
                    continue
                img = cv2.cvtColor(cv2.imread(str(sp)), cv2.COLOR_BGR2RGB)
                res_off = pipeline.inspect(
                    img, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_feedback=False
                )
                res_on = pipeline.inspect(
                    img, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_feedback=True
                )

                assert res_on.feedback_active is True
                assert res_on.adapted_anomaly_heatmap_overlay is not None
                assert res_off.feedback_active is False

                # Exact decision & score invariance
                assert res_on.decision == res_off.decision
                assert res_on.fused_score == pytest.approx(res_off.fused_score)
                assert res_on.yolo_score == pytest.approx(res_off.yolo_score)
                assert res_on.patchcore_score == pytest.approx(res_off.patchcore_score)
                assert res_on.reason == res_off.reason
        finally:
            pipeline.feedback_model = orig_model

    def test_no_test_split_leakage_in_simulation_and_training(self, tmp_path: Path):
        from src.utils.artifacts import load_split_with_hash

        split_file = _REPO_ROOT / "splits" / "bottle_seed42.json"
        if not split_file.exists():
            pytest.skip("splits/bottle_seed42.json not found")

        split_data, _ = load_split_with_hash("bottle", seed=42, splits_dir=_REPO_ROOT / "splits", verify_hash=True)
        test_imgs = {x["image"] for x in split_data.get("test", [])}
        assert len(test_imgs) > 0

        # 1. Simulation only uses train/val
        sim_pq = tmp_path / "sim_feedback.parquet"
        simulate_feedback(category="bottle", seed=42, output_path=sim_pq, overwrite=True)
        sim_df = FeedbackStore(sim_pq).load()
        assert set(sim_df["image_id"].unique()).isdisjoint(test_imgs)
        assert bool(sim_df["is_simulated"].all())

        # 2. Training rejects any feedback containing a test-split image
        leaked_pq = tmp_path / "leaked_feedback.parquet"
        leaked_store = FeedbackStore(leaked_pq)
        leaked_img = next(iter(test_imgs))
        leaked_store.append(
            [{"image_id": leaked_img, "quadrant_idx": 0, "label": -1, "split": "review"}],
            is_simulated=False,
        )
        with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
            build_feedback_training_data(category="bottle", seed=42, store_path=leaked_pq)
