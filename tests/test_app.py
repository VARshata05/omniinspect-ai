"""Tests for OmniInspect-AI Streamlit application logic and acceptance criteria (Prompt 9).

Acceptance Criterion:
- Works on a clean and a darkened image of the same item and the decision text reflects the change.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.app.app import (
    DECISION_STYLES,
    build_condition_rows,
    build_heatmap_legend_image,
    check_model_artifacts,
    decode_uploaded_image,
    format_history_csv,
    format_verdict_summary,
    get_pipeline,
    load_app_settings,
    render_blended_heatmap,
)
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
    pipe = InspectionPipeline(category="bottle")
    yield pipe
    del pipe
    gc.collect()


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


class TestAppUIPresentation:
    """Verify UI helpers, calibrated threshold loading, light theme, and AppTest rendering."""

    def test_theme_config_light_and_decision_colors(self):
        theme_path = _REPO_ROOT / ".streamlit" / "config.toml"
        assert theme_path.exists()
        txt = theme_path.read_text(encoding="utf-8")
        assert 'base = "light"' in txt
        assert 'font = "sans serif"' in txt

        assert DECISION_STYLES["ACCEPT"]["color"] == "#1B7F4C"
        assert DECISION_STYLES["REJECT"]["color"] == "#B42318"
        assert DECISION_STYLES["REVIEW"]["color"] == "#B54708"

    def test_load_app_settings_reads_calibrated_and_config_values(self, tmp_path: Path):
        settings = load_app_settings(category="bottle")
        assert settings["threshold_source"] == "results/triage_eval.json"
        assert settings["t_low"] == pytest.approx(0.2751559, abs=1e-4)
        assert settings["t_high"] == pytest.approx(0.6858544, abs=1e-4)
        assert settings["embedding_cutoff"] == pytest.approx(0.25, abs=1e-4)
        assert settings["nominal_ranges"]["min_blur_laplacian_var"] == pytest.approx(8.0)

        # Fallback to config.yaml when triage_eval.json does not exist
        fb = load_app_settings(category="bottle", triage_eval_path=tmp_path / "missing.json")
        assert fb["threshold_source"] == "configs/config.yaml"
        assert fb["t_low"] == pytest.approx(0.35)
        assert fb["t_high"] == pytest.approx(0.65)
        assert fb["embedding_cutoff"] == pytest.approx(0.25)

    def test_condition_rows_and_verdict_copy_no_uncalibrated_confidence(self, pipeline: InspectionPipeline):
        dummy = np.full((128, 128, 3), 140, dtype=np.uint8)
        res = pipeline.inspect(dummy)
        reason, action = format_verdict_summary(res)
        assert isinstance(reason, str) and len(reason) > 0
        assert "Recommended action:" in action
        assert "confidence" not in reason.lower()
        assert "%" not in reason

        rows = build_condition_rows(
            {
                "cond_mean_brightness": 0.54,
                "cond_contrast": 0.35,
                "cond_blur_laplacian_var": 40.0,
                "embedding_distance": 0.16,
            },
            nominal_ranges={
                "min_brightness": 0.45,
                "max_brightness": 0.80,
                "min_contrast": 0.25,
                "min_blur_laplacian_var": 8.0,
            },
            embedding_cutoff=0.172,
        )
        assert all(r["Status"] == "Normal" for r in rows)

        bad_rows = build_condition_rows(
            {
                "cond_mean_brightness": 0.20,
                "cond_contrast": 0.10,
                "cond_blur_laplacian_var": 3.0,
                "embedding_distance": 0.45,
            },
            nominal_ranges={
                "min_brightness": 0.45,
                "max_brightness": 0.80,
                "min_contrast": 0.25,
                "min_blur_laplacian_var": 8.0,
            },
            embedding_cutoff=0.172,
        )
        assert all(r["Status"] == "Out of range" for r in bad_rows)

    def test_heatmap_blend_equal_size_and_history_csv(self):
        base = np.full((224, 224, 3), 120, dtype=np.uint8)
        amap = np.linspace(0.0, 1.0, 28 * 28, dtype=np.float32).reshape(28, 28)
        blended = render_blended_heatmap(base, amap, opacity=0.35)
        assert blended.shape == base.shape
        assert blended.dtype == np.uint8

        legend = build_heatmap_legend_image()
        assert legend.shape == (16, 360, 3)

        csv_txt = format_history_csv([{"decision": "ACCEPT", "fused_score": 0.48}])
        assert "decision,fused_score" in csv_txt
        assert "ACCEPT,0.48" in csv_txt

    def test_streamlit_apptest_renders_and_caches_history_on_opacity_change(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        try:
            at = AppTest.from_file(str(_REPO_ROOT / "src" / "app" / "app.py"), default_timeout=60).run()
            assert not at.exception, f"AppTest raised exception: {at.exception}"
            assert not at.error, f"AppTest rendered errors: {[e.value for e in at.error]}"

            # Collapsed Advanced expander in sidebar
            adv = [e for e in at.sidebar.expander if e.label == "Advanced"]
            assert len(adv) == 1
            assert adv[0].proto.expanded is False

            # Verify no uncalibrated "Decision Confidence" text appears anywhere
            all_md = "\n".join(m.value for m in at.markdown)
            assert "Decision Confidence" not in all_md

            # History recorded once on initial run; changing opacity slider must NOT duplicate history
            initial_hist_len = len(at.session_state["decision_history"])
            assert initial_hist_len == 1
            opacity_sliders = [s for s in at.slider if s.label == "Heatmap Opacity"]
            assert len(opacity_sliders) == 1
            opacity_sliders[0].set_value(0.75).run()
            assert not at.exception
            assert len(at.session_state["decision_history"]) == initial_hist_len
        finally:
            st.cache_resource.clear()
            gc.collect()

    def test_clear_error_and_empty_states(self, tmp_path: Path):
        import io
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from unittest.mock import patch

        # 1. Missing memory bank & missing YOLO weights messages
        empty_w = tmp_path / "weights"
        empty_c = tmp_path / "cache"
        empty_w.mkdir()
        empty_c.mkdir()

        err_pc, _ = check_model_artifacts("bottle", weights_dir=empty_w, cache_dir=empty_c)
        assert err_pc is not None and "memory bank" in err_pc.lower()

        # Create dummy hash-resolved cache file, test missing YOLO weights warning/error
        from src.utils.artifacts import (
            compute_patchcore_config_hash,
            resolve_patchcore_cache_file,
        )

        cfg_hash = compute_patchcore_config_hash("resnet18", ["layer2", "layer3"], 0.10, 3, 42, True)
        dummy_cache = resolve_patchcore_cache_file("bottle", 42, "resnet18", 0.10, "", cfg_hash, cache_dir=empty_c)
        dummy_cache.write_bytes(b"stub")
        with patch("src.app.app._REPO_ROOT", tmp_path):
            err_yolo, _ = check_model_artifacts("bottle", seed=42, weights_dir=empty_w, cache_dir=empty_c)
            assert err_yolo is not None and "yolo weights" in err_yolo.lower()

        # 2. Unsupported file & corrupt image messages
        class _FakeUpload:
            def __init__(self, name: str, data: bytes) -> None:
                self.name = name
                self._buf = io.BytesIO(data)

            def read(self, *args):
                return self._buf.read(*args)

            def seek(self, *args):
                return self._buf.seek(*args)

            def tell(self):
                return self._buf.tell()

        img_none, err_pdf, _ = decode_uploaded_image(_FakeUpload("report.pdf", b"%PDF-1.4"))
        assert img_none is None
        assert err_pdf is not None and "unsupported file" in err_pdf.lower()

        img_bad, err_corrupt, _ = decode_uploaded_image(_FakeUpload("broken.png", b"not-a-png"))
        assert img_bad is None
        assert err_corrupt is not None and "unreadable" in err_corrupt.lower()

        # 3. No image yet (File Upload) & No webcam (Camera Input) in AppTest
        try:
            at = AppTest.from_file(str(_REPO_ROOT / "src" / "app" / "app.py"), default_timeout=60).run()
            assert not at.exception

            src_radio = [r for r in at.sidebar.radio if r.label == "Image Source"][0]
            src_radio.set_value("File Upload").run()
            assert any("no image uploaded yet" in i.value.lower() for i in at.info)

            src_radio = [r for r in at.sidebar.radio if r.label == "Image Source"][0]
            src_radio.set_value("Camera Input").run()
            assert any("no webcam" in i.value.lower() for i in at.info)
        finally:
            st.cache_resource.clear()
            gc.collect()

    def test_get_pipeline_uses_cache_resource(self):
        import streamlit as st

        assert hasattr(get_pipeline, "clear"), "get_pipeline must be decorated with @st.cache_resource"
        try:
            p1 = get_pipeline("bottle")
            p2 = get_pipeline("bottle")
            assert p1 is p2
        finally:
            st.cache_resource.clear()
            gc.collect()


class TestOldAppDecisionParity:
    """Verify the redesigned UI yields identical decisions to the old app on the same samples."""

    def test_decisions_match_old_app_on_preset_and_shifted_samples(self, pipeline: InspectionPipeline):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from src.shifts import apply_shift

        sample_paths = {
            "Clean Normal Bottle": _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good" / "000.png",
            "Defective Bottle (Broken Large - Known)": _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_large" / "000.png",
            "Defective Bottle (Contamination - Unknown)": _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "contamination" / "000.png",
        }
        for p in sample_paths.values():
            if not p.exists():
                pytest.skip(f"Missing sample image: {p}")

        # Old app default thresholds (HEAD:src/app/app.py: t_low=0.35, t_high=0.65, emb=0.065)
        old_t_low, old_t_high, old_emb = 0.35, 0.65, 0.065

        try:
            at = AppTest.from_file(str(_REPO_ROOT / "src" / "app" / "app.py"), default_timeout=60).run()
            assert not at.exception

            # Set Advanced sliders to match old app defaults
            [s for s in at.sidebar.slider if s.label == "Accept Threshold (t_low)"][0].set_value(old_t_low)
            [s for s in at.sidebar.slider if s.label == "Reject Threshold (t_high)"][0].set_value(old_t_high)
            [s for s in at.sidebar.slider if s.label == "Manifold Drift Cutoff (tau_emb)"][0].set_value(old_emb)

            for sample_label, img_path in sample_paths.items():
                img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
                expected = pipeline.inspect(
                    img_rgb, t_low=old_t_low, t_high=old_t_high, embedding_cutoff=old_emb
                )

                [sb for sb in at.sidebar.selectbox if sb.label == "Sample Item"][0].select(sample_label)
                at.run()
                assert not at.exception

                actual = at.session_state["last_result"]
                assert actual.decision == expected.decision
                assert actual.fused_score == pytest.approx(expected.fused_score)
                assert actual.yolo_score == pytest.approx(expected.yolo_score)
                assert actual.patchcore_score == pytest.approx(expected.patchcore_score)

                # Rendered verdict card displays exact decision and fused score
                verdict_html = "\n".join(m.value for m in at.markdown if "verdict-card" in m.value)
                assert expected.decision in verdict_html
                assert f"{expected.fused_score:.3f}" in verdict_html

            # Also verify severe darkening (Brightness Level 4) parity
            clean_rgb = cv2.cvtColor(
                cv2.imread(str(sample_paths["Clean Normal Bottle"])), cv2.COLOR_BGR2RGB
            )
            dark_rgb = apply_shift(clean_rgb, "brightness", 4, seed=42)
            expected_dark = pipeline.inspect(
                dark_rgb, t_low=old_t_low, t_high=old_t_high, embedding_cutoff=old_emb
            )
            [sb for sb in at.sidebar.selectbox if sb.label == "Sample Item"][0].select("Clean Normal Bottle")
            [sb for sb in at.sidebar.selectbox if sb.label == "Simulated Condition Shift"][0].select(
                "Severe Darkening (Brightness Level 4)"
            )
            at.run()
            assert not at.exception
            actual_dark = at.session_state["last_result"]
            assert actual_dark.decision == expected_dark.decision == "REVIEW"
            assert actual_dark.fused_score == pytest.approx(expected_dark.fused_score)
        finally:
            st.cache_resource.clear()
            gc.collect()

    def test_clean_good_images_accept_and_defects_do_not_escape_under_app_defaults(
        self, pipeline: InspectionPipeline
    ):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        settings = load_app_settings(category="bottle")
        t_low = settings["t_low"]
        t_high = settings["t_high"]
        emb_cut = settings["embedding_cutoff"]

        good_dir = _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "good"
        if not good_dir.exists():
            pytest.skip("MVTec bottle test/good not found")

        # Verify all 20 clean good images ACCEPT (including higher-emb clean items 002, 006, 015)
        for p in sorted(good_dir.glob("*.png")):
            img_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            res = pipeline.inspect(img_rgb, t_low=t_low, t_high=t_high, embedding_cutoff=emb_cut)
            assert res.decision == "ACCEPT", (
                f"Clean image {p.name} unexpectedly routed to {res.decision}: "
                f"fused={res.fused_score:.3f}, pc={res.patchcore_score:.3f}, emb={res.condition_indicators['embedding_distance']:.4f}"
            )

        # Verify defective items never route to ACCEPT under the exact same settings
        defect_samples = [
            _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_large" / "000.png",
            _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_small" / "001.png",
            _REPO_ROOT / "data" / "mvtec" / "bottle" / "test" / "contamination" / "000.png",
        ]
        for dp in defect_samples:
            if not dp.exists():
                continue
            img_rgb = cv2.cvtColor(cv2.imread(str(dp)), cv2.COLOR_BGR2RGB)
            res = pipeline.inspect(img_rgb, t_low=t_low, t_high=t_high, embedding_cutoff=emb_cut)
            assert res.decision in ("REJECT", "REVIEW"), f"Defective sample {dp} escaped to ACCEPT!"

        # Verify Streamlit AppTest default startup screen renders ACCEPT for Clean Normal Bottle presets
        try:
            at = AppTest.from_file(str(_REPO_ROOT / "src" / "app" / "app.py"), default_timeout=60).run()
            assert not at.exception
            assert at.session_state["last_result"].decision == "ACCEPT"

            [sb for sb in at.sidebar.selectbox if sb.label == "Sample Item"][0].select(
                "Clean Normal Bottle (Sample 2)"
            )
            at.run()
            assert not at.exception
            assert at.session_state["last_result"].decision == "ACCEPT"
        finally:
            st.cache_resource.clear()
            gc.collect()


