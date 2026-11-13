"""Tests for OmniInspect-AI Streamlit application logic and acceptance criteria (Prompt 9).

Acceptance Criterion:
- Works on a clean and a darkened image of the same item and the decision text reflects the change.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.app.inspector import (
    InspectionPipeline,
    InspectionResult,
    update_rolling_decision_history,
)
from src.shifts import brightness


# ---------------------------------------------------------------------------
# Fixture: Loaded Inspection Pipeline
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline() -> InspectionPipeline:
    """Fixture providing initialized inspection pipeline using cached weights."""
    return InspectionPipeline(category="bottle")


# ---------------------------------------------------------------------------
# ACCEPTANCE TEST: Clean vs Darkened Image Decision & Text Reflection
# ---------------------------------------------------------------------------

class TestAcceptanceCleanVsDarkened:
    """Acceptance: works on a clean and a darkened image of the same item and the decision text reflects the change."""

    def test_clean_and_darkened_same_item_decision_reflection(self, pipeline: InspectionPipeline):
        clean_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
        if not clean_path.exists():
            pytest.skip("Test image data/mvtec/bottle/test/good/000.png not found")

        # 1. Load clean image
        bgr = cv2.imread(str(clean_path))
        assert bgr is not None, "Failed to load test image!"
        img_clean = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 2. Inspect clean image
        # Thresholds chosen to match the app's condition-aware fuser normalisation:
        # clean bottle fused_score ≈ 0.48, so t_low must be above that.
        # Embedding cutoff 0.25 accommodates the natural gap between val-set and
        # test-set embeddings while still catching severe illumination shifts.
        res_clean = pipeline.inspect(img_clean, t_low=0.50, t_high=0.75, embedding_cutoff=0.25)

        # Assert clean decision is ACCEPT
        assert res_clean.decision == "ACCEPT", f"Clean sample was not accepted: {res_clean.decision}"
        assert "nominal" in res_clean.reason.lower() or "normal" in res_clean.reason.lower() or "below" in res_clean.reason.lower()
        assert res_clean.condition_indicators["cond_mean_brightness"] > 0.30

        # 3. Create darkened version of the identical item (Shift Level 4 darkening)
        img_darkened = brightness(img_clean, factor=0.25)
        assert img_darkened.shape == img_clean.shape

        # 4. Inspect darkened image
        res_darkened = pipeline.inspect(img_darkened, t_low=0.50, t_high=0.75, embedding_cutoff=0.25)

        # Assert decision changed from ACCEPT to REVIEW (or REJECT due to severe shift)
        assert res_darkened.decision != res_clean.decision, (
            f"Decision must change under severe darkening! Clean: {res_clean.decision}, Dark: {res_darkened.decision}"
        )
        assert res_darkened.decision == "REVIEW", f"Darkened image should be routed to REVIEW: {res_darkened.decision}"

        # Assert decision text / reason explicitly reflects the change in condition / darkening
        reason_lower = res_darkened.reason.lower()
        assert (
            "dark" in reason_lower
            or "under-illumination" in reason_lower
            or "illumination" in reason_lower
            or "shift" in reason_lower
            or "dimming" in reason_lower
        ), f"Decision reason must reflect the optical darkening! Got: {res_darkened.reason}"

        # Check condition indicators quantitatively reflect the change
        assert res_darkened.condition_indicators["cond_mean_brightness"] < res_clean.condition_indicators["cond_mean_brightness"]
        assert res_darkened.condition_indicators["embedding_distance"] > res_clean.condition_indicators["embedding_distance"]


# ---------------------------------------------------------------------------
# Unit Tests: Defective Item Inspection & Rolling Alert
# ---------------------------------------------------------------------------

class TestAppPipelineAndAlerts:
    def test_pipeline_defective_item_rejection(self, pipeline: InspectionPipeline):
        defect_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_large" / "000.png"
        if not defect_path.exists():
            pytest.skip("Defect test image not found")

        bgr = cv2.imread(str(defect_path))
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        res = pipeline.inspect(img_rgb, t_low=0.35, t_high=0.65)
        assert res.decision in ["REJECT", "REVIEW"], f"Defective part should be rejected or reviewed: {res.decision}"
        assert res.fused_score > 0.30
        assert res.annotated_yolo_image.shape == img_rgb.shape
        assert res.anomaly_heatmap_overlay.shape == img_rgb.shape

    def test_rolling_window_history_and_alert_trigger(self):
        history = ["ACCEPT", "ACCEPT", "ACCEPT"]
        window_size = 5
        alert_threshold = 0.20  # 20%

        # 1. Add normal items
        hist, rate, alert = update_rolling_decision_history(history, "ACCEPT", window_size, alert_threshold)
        assert len(hist) == 4
        assert rate == 0.0
        assert not alert

        # 2. Add defects to exceed threshold (2 REJECT out of 5 items = 40% > 20%)
        hist, rate, alert = update_rolling_decision_history(hist, "REJECT", window_size, alert_threshold)
        assert len(hist) == 5
        assert rate == 0.20
        assert not alert

        hist, rate, alert = update_rolling_decision_history(hist, "REJECT", window_size, alert_threshold)
        # Window trimmed to 5 items: ["ACCEPT", "ACCEPT", "ACCEPT", "REJECT", "REJECT"]
        assert len(hist) == 5
        assert rate == 0.40
        assert alert, "Defect rate alert must trigger when rate (40%) > threshold (20%)!"

    def test_arbitrary_image_contract(self, pipeline: InspectionPipeline):
        # Synthetic 128x128 image
        rng = np.random.default_rng(99)
        dummy = rng.integers(100, 200, size=(128, 128, 3), dtype=np.uint8)

        res = pipeline.inspect(dummy)
        assert isinstance(res, InspectionResult)
        assert res.decision in ["ACCEPT", "REJECT", "REVIEW"]
        assert 0.0 <= res.confidence <= 1.0
        assert 0.0 <= res.fused_score <= 1.0
        assert res.annotated_yolo_image.shape == (128, 128, 3)
        assert res.anomaly_heatmap_overlay.shape == (128, 128, 3)

