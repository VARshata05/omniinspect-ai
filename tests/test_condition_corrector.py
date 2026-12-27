"""Unit and integration tests for Feature 2: Automatic Image-Condition Correction.

Covers:
1. Individual correction steps (gamma for dim/glare, LAB CLAHE, blur-scaled unsharp mask) and caps.
2. Severity classifier (nominal / mild / moderate / severe) and severe-bypass rule.
3. All 3 strict safety rules (non-nominal post-correction, embedding-distance increase, similarity guard).
4. OFF == baseline guarantee (default config and enable_correction=False).
5. Zero test-split leakage check for calibration helper.
"""

from __future__ import annotations

import copy
import gc
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_correction import _calibrate_on_val
from src.app.inspector import InspectionPipeline
from src.feature_table import extract_condition_features
from src.preprocessing import ConditionCorrector, correct, load_condition_correction_config
from src.shifts import apply_shift, brightness, contrast, gaussian_blur


def _make_textured_rgb(mean_val: int = 135) -> np.ndarray:
    """Create a deterministic synthetic textured RGB image within nominal bounds."""
    img = np.full((224, 224, 3), 230, dtype=np.uint8)
    # High-contrast bottle-like dark foreground on bright background (contrast ~0.36, brightness ~0.54)
    img[:, :112] = 45
    cv2.circle(img, (112, 112), 55, (140, 140, 140), -1)
    for k in range(20, 210, 16):
        cv2.line(img, (k, 20), (k, 204), (90, 180, 120), 2)
    return img


class TestConditionCorrectorUnits:
    """Unit tests for gamma, CLAHE, unsharp masking, caps, and severity classification."""

    def test_nominal_image_needs_no_correction(self):
        img = _make_textured_rgb()
        cond = extract_condition_features(img)
        corrector = ConditionCorrector()
        assert corrector.classify_severity(cond) == "nominal"
        out, steps = corrector.correct(img, cond)
        assert steps == []
        assert np.array_equal(out, img)

    def test_gamma_brightens_dim_image_within_cap(self):
        img = _make_textured_rgb()
        # Mild darkening -> brightness around ~0.35 (between severity 0.25 and nominal 0.45)
        dim_img = brightness(img, factor=0.65)
        cond_before = extract_condition_features(dim_img)
        corrector = ConditionCorrector()
        severity = corrector.classify_severity(cond_before)
        assert severity in ("mild", "moderate")

        out, steps = correct(dim_img, cond_before)
        assert any(s.startswith("gamma(") for s in steps)
        cond_after = extract_condition_features(out)
        assert cond_after["cond_mean_brightness"] > cond_before["cond_mean_brightness"]

        # Verify gamma cap is respected even for very dark image
        very_dark = np.full((64, 64, 3), 10, dtype=np.uint8)
        _, dark_steps = corrector.correct(very_dark, extract_condition_features(very_dark))
        gamma_step = [s for s in dark_steps if s.startswith("gamma(")][0]
        g_val = float(gamma_step.split("g=")[1].rstrip(")"))
        assert g_val <= corrector.gamma_cfg["max_gamma"] + 1e-6

    def test_gamma_darkens_glare_within_min_cap(self):
        img = _make_textured_rgb()
        bright_img = np.clip(img.astype(np.float32) + 120.0, 0, 255).astype(np.uint8)
        cond_before = extract_condition_features(bright_img)
        assert cond_before["cond_mean_brightness"] > 0.80

        corrector = ConditionCorrector()
        out, steps = corrector.correct(bright_img, cond_before)
        assert any(s.startswith("gamma(") for s in steps)
        cond_after = extract_condition_features(out)
        assert cond_after["cond_mean_brightness"] < cond_before["cond_mean_brightness"]

        gamma_step = [s for s in steps if s.startswith("gamma(")][0]
        g_val = float(gamma_step.split("g=")[1].rstrip(")"))
        assert g_val >= corrector.gamma_cfg["min_gamma"] - 1e-6

    def test_clahe_increases_contrast_on_low_contrast_image(self):
        img = _make_textured_rgb()
        low_c = contrast(img, factor=0.50)
        cond_before = extract_condition_features(low_c)
        assert cond_before["cond_contrast"] < 0.25

        corrector = ConditionCorrector()
        out, steps = corrector.correct(low_c, cond_before)
        assert any(s.startswith("clahe(") for s in steps)
        cond_after = extract_condition_features(out)
        assert cond_after["cond_contrast"] > cond_before["cond_contrast"]

    def test_unsharp_mask_increases_focus_and_caps_strength(self):
        img = _make_textured_rgb()
        blurry = gaussian_blur(img, sigma=3.0)
        cond_before = extract_condition_features(blurry)
        assert cond_before["cond_blur_laplacian_var"] < 8.0

        corrector = ConditionCorrector()
        out, steps = corrector.correct(blurry, cond_before)
        assert any(s.startswith("unsharp_mask(") for s in steps)
        cond_after = extract_condition_features(out)
        assert cond_after["cond_blur_laplacian_var"] > cond_before["cond_blur_laplacian_var"]

        sharp_step = [s for s in steps if s.startswith("unsharp_mask(")][0]
        strength = float(sharp_step.split("strength=")[1].rstrip(")"))
        assert 0.0 < strength <= float(corrector.sharpen_cfg["max_strength"]) + 1e-6

    def test_severity_classifier_boundaries(self):
        corrector = ConditionCorrector()
        assert corrector.classify_severity(
            {"cond_mean_brightness": 0.54, "cond_contrast": 0.35, "cond_blur_laplacian_var": 35.0}
        ) == "nominal"
        assert corrector.classify_severity(
            {"cond_mean_brightness": 0.42, "cond_contrast": 0.32, "cond_blur_laplacian_var": 25.0}
        ) == "mild"
        # Verify blur severity boundary
        assert corrector.classify_severity(
            {"cond_mean_brightness": 0.54, "cond_contrast": 0.35, "cond_blur_laplacian_var": 5.0}
        ) == "mild"
        assert corrector.classify_severity(
            {"cond_mean_brightness": 0.30, "cond_contrast": 0.16, "cond_blur_laplacian_var": 5.0}
        ) == "moderate"
        # Severe brightness (< 0.25)
        assert corrector.classify_severity(
            {"cond_mean_brightness": 0.15, "cond_contrast": 0.20, "cond_blur_laplacian_var": 25.0}
        ) == "severe"
        # Severe embedding distance far above tau_emb
        assert corrector.classify_severity(
            {"cond_mean_brightness": 0.42, "cond_contrast": 0.32, "cond_blur_laplacian_var": 25.0},
            embedding_distance=0.95,
            embedding_cutoff=0.20,
        ) == "severe"


@pytest.fixture(scope="module")
def pipeline() -> InspectionPipeline:
    pipe = InspectionPipeline(category="bottle")
    yield pipe
    del pipe
    gc.collect()


class TestInspectionPipelineCorrectionSafety:
    """Integration tests for severe bypass, safety rules, and OFF == baseline."""

    def test_config_defaults_to_disabled(self):
        cfg = load_condition_correction_config(_REPO_ROOT / "configs" / "config.yaml")
        assert cfg["enabled"] is False

    def test_off_equals_baseline_identical(self, pipeline: InspectionPipeline):
        clean_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
        if not clean_path.exists():
            pytest.skip("bottle test/good/000.png not found")

        img = cv2.cvtColor(cv2.imread(str(clean_path)), cv2.COLOR_BGR2RGB)
        dim = apply_shift(img, "gamma", 2)

        res_default = pipeline.inspect(dim, t_low=0.50, t_high=0.75, embedding_cutoff=0.25)
        res_off = pipeline.inspect(
            dim, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_correction=False
        )
        assert res_default.decision == res_off.decision
        assert res_default.fused_score == pytest.approx(res_off.fused_score)
        assert res_default.yolo_score == pytest.approx(res_off.yolo_score)
        assert res_default.patchcore_score == pytest.approx(res_off.patchcore_score)
        assert res_default.reason == res_off.reason
        assert res_default.applied_corrections == []
        assert res_default.corrected_image is None

    def test_severe_level4_bypasses_correction_and_routes_review(self, pipeline: InspectionPipeline):
        clean_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
        if not clean_path.exists():
            pytest.skip("bottle test/good/000.png not found")

        img = cv2.cvtColor(cv2.imread(str(clean_path)), cv2.COLOR_BGR2RGB)
        severe_dark = apply_shift(img, "brightness", 4)  # factor=0.25

        res = pipeline.inspect(
            severe_dark, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_correction=True
        )
        assert res.decision == "REVIEW"
        assert res.correction_severity == "severe"
        assert res.applied_corrections == []
        assert res.corrected_image is None
        assert res.correction_safety_flags.get("severe_bypass") is True

    def test_safety_rule_embedding_distance_increase_forces_review(self, pipeline: InspectionPipeline):
        clean_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
        if not clean_path.exists():
            pytest.skip("bottle test/good/000.png not found")

        img = cv2.cvtColor(cv2.imread(str(clean_path)), cv2.COLOR_BGR2RGB)
        mild_dim = apply_shift(img, "gamma", 2)

        # Force compute_embedding_distance to return a smaller value before correction (0.10)
        # and a larger value after correction (0.18), even though both are below embedding_cutoff=0.25.
        with patch.object(pipeline, "compute_embedding_distance", side_effect=[0.10, 0.18]):
            res = pipeline.inspect(
                mild_dim, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_correction=True
            )

        assert res.applied_corrections, "Correction should have run for mild gamma shift"
        assert res.correction_safety_flags.get("embedding_distance_increased") is True
        assert res.decision == "REVIEW"
        assert "embedding distance increased" in res.reason.lower()

    def test_safety_rule_still_non_nominal_forces_review(self, pipeline: InspectionPipeline):
        clean_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
        if not clean_path.exists():
            pytest.skip("bottle test/good/000.png not found")

        img = cv2.cvtColor(cv2.imread(str(clean_path)), cv2.COLOR_BGR2RGB)
        mild_dim = apply_shift(img, "gamma", 2)

        # Force is_nominal to False post-correction to verify safety guard
        with patch.object(pipeline.corrector, "is_nominal", return_value=False):
            res = pipeline.inspect(
                mild_dim, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_correction=True
            )

        assert res.correction_safety_flags.get("still_non_nominal") is True
        assert res.decision == "REVIEW"

    def test_safety_rule_similarity_guard_forces_review(self, pipeline: InspectionPipeline):
        clean_path = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png"
        if not clean_path.exists():
            pytest.skip("bottle test/good/000.png not found")

        img = cv2.cvtColor(cv2.imread(str(clean_path)), cv2.COLOR_BGR2RGB)
        mild_dim = apply_shift(img, "gamma", 2)

        orig_safety = copy.deepcopy(pipeline.corrector.safety_cfg)
        try:
            pipeline.corrector.safety_cfg["min_ssim"] = 0.9999
            res = pipeline.inspect(
                mild_dim, t_low=0.50, t_high=0.75, embedding_cutoff=0.25, enable_correction=True
            )
            assert res.correction_safety_flags.get("similarity_guard_failed") is True
            assert res.decision == "REVIEW"
        finally:
            pipeline.corrector.safety_cfg = orig_safety

    def test_no_test_split_leakage_in_eval_calibration(self, tmp_path: Path):
        # Build tiny synthetic parquet with overlapping val/test image_id to verify leakage guard
        rows = []
        for split in ("val", "test"):
            for i, lbl in enumerate(["good", "defective"]):
                rows.append({
                    "image_id": "leaked_image.png" if i == 0 else f"{split}_{i}.png",
                    "split": split,
                    "category": "bottle",
                    "seed": 42,
                    "label": lbl,
                    "defect_type": "broken_large" if lbl == "defective" else "good",
                    "novelty": "known" if lbl == "defective" else "good",
                    "shift_name": "brightness",
                    "shift_level": 0,
                    "cond_mean_brightness": 0.54,
                    "cond_contrast": 0.35,
                    "cond_blur_laplacian_var": 35.0,
                    "cond_lr_brightness_diff": 0.0,
                    "cond_tb_brightness_diff": 0.0,
                    "yolo_max_conf": 0.9 if lbl == "defective" else 0.0,
                    "yolo_num_boxes": 1.0 if lbl == "defective" else 0.0,
                    "yolo_total_box_area": 0.05 if lbl == "defective" else 0.0,
                    "yolo_top_class": 0.0 if lbl == "defective" else -1.0,
                    "pc_score_raw": 3.0 if lbl == "defective" else 1.2,
                    "pc_score_zscore": 10.0 if lbl == "defective" else 0.0,
                    "pc_map_area_above_thr": 0.1 if lbl == "defective" else 0.0,
                    "pc_knn_dist_to_normal": 0.4 if lbl == "defective" else 0.1,
                    "agree_iou": 0.5 if lbl == "defective" else 0.0,
                    "agree_yolo_in_map": 0.5 if lbl == "defective" else 0.0,
                    "agree_map_in_yolo": 0.5 if lbl == "defective" else 0.0,
                })
        pq_path = tmp_path / "leaked.parquet"
        pq.write_table(pa.Table.from_pylist(rows), str(pq_path))
        with pytest.raises(AssertionError, match="leakage"):
            _calibrate_on_val("bottle", pq_path, {"system": {"seed": 42}, "triage": {}})
