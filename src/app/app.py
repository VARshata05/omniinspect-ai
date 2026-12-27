"""OmniInspect-AI: Industrial Multimodal Inspection & Triage Dashboard.

Presentation-only Streamlit interface over InspectionPipeline:
1. Top verdict strip: ACCEPT / REJECT / REVIEW, one-sentence reason, recommended action.
2. Middle comparison: Original image with detector boxes beside PatchCore anomaly
   heatmap at equal size, with a JET heatmap legend and opacity slider.
3. Condition readings below: measured optical telemetry, calibrated normal ranges,
   and explicit "Normal" / "Out of range" markers.
4. Sidebar: image source first; thresholds, shift simulation, and Phase 2 toggles
   inside a collapsed "Advanced" section loaded from config/calibrated results.
5. History tab: recent inspections table, rolling defect rate, alert banner, CSV export.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.app.inspector import InspectionPipeline, InspectionResult, update_rolling_decision_history
from src.feedback import FeedbackStore, draw_quadrant_grid_overlay
from src.shifts import apply_shift
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    load_split_with_hash,
    resolve_patchcore_cache_file,
    yolo_weights_path,
)

# Decision palette strictly reserved for ACCEPT / REJECT / REVIEW verdicts
DECISION_STYLES: Dict[str, Dict[str, str]] = {
    "ACCEPT": {"color": "#1B7F4C", "bg": "#ECFDF3", "label": "ACCEPT"},
    "REJECT": {"color": "#B42318", "bg": "#FEF3F2", "label": "REJECT"},
    "REVIEW": {"color": "#B54708", "bg": "#FFFAEB", "label": "REVIEW"},
}

RECOMMENDED_ACTIONS: Dict[str, str] = {
    "ACCEPT": "Recommended action: Pass item to the next production stage.",
    "REJECT": "Recommended action: Quarantine item and log the defect.",
    "REVIEW": "Recommended action: Route item to a human inspector for manual verification.",
}


def load_app_settings(
    category: str = "bottle",
    config_path: Optional[Path] = None,
    triage_eval_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load thresholds, nominal optical ranges, and defaults from config and calibrated results."""
    cfg_file = config_path or (_REPO_ROOT / "configs" / "config.yaml")
    eval_file = triage_eval_path or (_REPO_ROOT / "results" / "triage_eval.json")

    cfg: Dict[str, Any] = {}
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    triage_cfg = cfg.get("triage", {}) or {}
    corr_cfg = cfg.get("condition_correction", {}) or {}
    fb_cfg = cfg.get("feedback", {}) or {}
    nominal = corr_cfg.get("nominal_ranges", {}) or {}
    sev_cutoffs = corr_cfg.get("severity_cutoffs", {}) or {}

    # Baseline config fallback thresholds
    t_low = float(triage_cfg.get("tau_accept", 0.35))
    t_high = float(triage_cfg.get("tau_reject", 0.65))
    cfg_emb_floor = float(
        triage_cfg.get(
            "embedding_cutoff",
            float(sev_cutoffs.get("max_embedding_distance_ratio", 3.5)) * 0.05,
        )
    )
    embedding_cutoff = cfg_emb_floor
    threshold_source = "configs/config.yaml"

    # Override with calibrated validation thresholds from results/triage_eval.json when available
    if eval_file.exists():
        try:
            with open(eval_file, "r", encoding="utf-8") as f:
                triage_eval = json.load(f)
            if triage_eval.get("category") == category:
                policies = triage_eval.get("calibrated_policies", {}) or {}
                chosen = (
                    policies.get("logistic_regression_branch_condition")
                    or policies.get("patchcore_only")
                )
                if isinstance(chosen, dict):
                    t_low = float(chosen.get("t_low", t_low))
                    t_high = float(chosen.get("t_high", t_high))
                    emb_val = chosen.get("embedding_cutoff")
                    if emb_val is not None and np.isfinite(float(emb_val)):
                        # Respect configured clean floor so small val split variance does not push nominal good items to REVIEW
                        embedding_cutoff = max(float(emb_val), cfg_emb_floor)
                    threshold_source = "results/triage_eval.json"
        except (OSError, ValueError, TypeError):
            pass

    # Discover categories with cached PatchCore memory bank (or fallback to eval_categories)
    cache_dir = _REPO_ROOT / "results" / "cache" / "patchcore"
    candidate_cats = cfg.get("dataset", {}).get(
        "eval_categories", cfg.get("dataset", {}).get("categories", ["bottle"])
    )
    available_categories: List[str] = []
    for cat in candidate_cats:
        if any(cache_dir.glob(f"{cat}_*resnet18*.pt")):
            available_categories.append(str(cat))
    if not available_categories:
        available_categories = [str(c) for c in candidate_cats] or ["bottle"]

    available_seeds = [int(s) for s in cfg.get("system", {}).get("seeds", [42, 123, 456])]

    return {
        "available_categories": available_categories,
        "available_seeds": available_seeds,
        "t_low": t_low,
        "t_high": t_high,
        "embedding_cutoff": embedding_cutoff,
        "threshold_source": threshold_source,
        "nominal_ranges": {
            "min_brightness": float(nominal.get("min_brightness", 0.45)),
            "max_brightness": float(nominal.get("max_brightness", 0.80)),
            "min_contrast": float(nominal.get("min_contrast", 0.25)),
            "min_blur_laplacian_var": float(nominal.get("min_blur_laplacian_var", 8.0)),
        },
        "correction_enabled_default": bool(corr_cfg.get("enabled", False)),
        "feedback_enabled_default": bool(fb_cfg.get("enabled", False)),
        "seed": int(cfg.get("system", {}).get("seed", 42)),
    }


def format_verdict_summary(result: InspectionResult) -> Tuple[str, str]:
    """Return a clean one-sentence reason and recommended action without uncalibrated probabilities."""
    decision = result.decision
    action = RECOMMENDED_ACTIONS.get(decision, RECOMMENDED_ACTIONS["REVIEW"])
    cond = result.condition_indicators or {}
    brightness_val = float(cond.get("cond_mean_brightness", 0.0))
    emb_dist = float(cond.get("embedding_distance", 0.0))

    if decision == "ACCEPT":
        sentence = (
            f"No defect signals crossed the acceptance limit "
            f"(fused score {result.fused_score:.3f}, brightness {brightness_val:.2f})."
        )
    elif decision == "REJECT":
        if result.yolo_classes:
            cls_list = ", ".join(sorted(set(result.yolo_classes)))
            sentence = (
                f"Known defect detected ({cls_list}; detector score {result.yolo_score:.3f}, "
                f"PatchCore score {result.patchcore_score:.3f})."
            )
        else:
            sentence = (
                f"Surface anomaly score ({result.patchcore_score:.3f}) and fused score "
                f"({result.fused_score:.3f}) exceeded the rejection threshold."
            )
    else:
        raw_reason = (result.reason or "").strip()
        if "Severe degradation bypassed" in raw_reason or "Severe under-illumination" in raw_reason:
            sentence = (
                f"Severe lighting or optical degradation detected (brightness {brightness_val:.2f}), "
                f"requiring manual verification."
            )
        elif "Correction Safety Guard" in raw_reason:
            sentence = "Automatic condition repair did not satisfy post-correction safety checks."
        elif "High optical glare" in raw_reason:
            sentence = f"High surface glare detected (brightness {brightness_val:.2f}), requiring manual verification."
        elif "Environmental condition shift" in raw_reason:
            sentence = (
                f"Optical manifold drift ({emb_dist:.3f}) exceeded the nominal cutoff, "
                f"so automated scoring was held for human review."
            )
        else:
            sentence = (
                f"Fused anomaly score ({result.fused_score:.3f}) fell inside the borderline review band."
            )

    return sentence, action


def render_blended_heatmap(
    base_rgb: np.ndarray,
    anomaly_map: Optional[np.ndarray],
    opacity: float = 0.45,
) -> np.ndarray:
    """Blend anomaly_map over base_rgb at matching (H, W) with configurable opacity."""
    h, w = base_rgb.shape[:2]
    if anomaly_map is None:
        return base_rgb.copy()

    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.shape != (h, w):
        amap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)

    lo = float(np.min(amap))
    hi = float(np.max(amap))
    norm_map = (amap - lo) / max(1e-6, hi - lo)
    heatmap_uint8 = np.clip(norm_map * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    alpha = float(np.clip(opacity, 0.0, 1.0))
    return cv2.addWeighted(base_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)


def build_heatmap_legend_image(width: int = 360, height: int = 16) -> np.ndarray:
    """Generate a horizontal RGB JET legend strip matching COLORMAP_JET."""
    gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    bgr = cv2.applyColorMap(gradient, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_condition_rows(
    condition_indicators: Dict[str, float],
    nominal_ranges: Dict[str, float],
    embedding_cutoff: float,
) -> List[Dict[str, str]]:
    """Build condition telemetry rows with calibrated normal ranges and explicit status marks."""
    mean_b = float(condition_indicators.get("cond_mean_brightness", 0.0))
    contrast = float(condition_indicators.get("cond_contrast", 0.0))
    lap_var = float(condition_indicators.get("cond_blur_laplacian_var", 0.0))
    emb_dist = float(condition_indicators.get("embedding_distance", 0.0))

    min_b = float(nominal_ranges.get("min_brightness", 0.45))
    max_b = float(nominal_ranges.get("max_brightness", 0.80))
    min_c = float(nominal_ranges.get("min_contrast", 0.25))
    min_blur = float(nominal_ranges.get("min_blur_laplacian_var", 8.0))

    return [
        {
            "Condition": "Brightness (Luminance)",
            "Measured": f"{mean_b:.3f}",
            "Normal Range": f"{min_b:.2f} – {max_b:.2f}",
            "Status": "Normal" if (min_b <= mean_b <= max_b) else "Out of range",
        },
        {
            "Condition": "Contrast (Luminance Std)",
            "Measured": f"{contrast:.3f}",
            "Normal Range": f">= {min_c:.2f}",
            "Status": "Normal" if contrast >= min_c else "Out of range",
        },
        {
            "Condition": "Sharpness (Laplacian Var)",
            "Measured": f"{lap_var:.1f}",
            "Normal Range": f">= {min_blur:.1f}",
            "Status": "Normal" if lap_var >= min_blur else "Out of range",
        },
        {
            "Condition": "Manifold Drift (k-NN Dist)",
            "Measured": f"{emb_dist:.4f}",
            "Normal Range": f"<= {embedding_cutoff:.3f}",
            "Status": "Normal" if emb_dist <= embedding_cutoff else "Out of range",
        },
    ]


def format_history_csv(records: List[Dict[str, Any]]) -> str:
    """Serialize inspection history records to CSV string for download."""
    if not records:
        return "timestamp,source,decision,fused_score,detector_score,patchcore_score,brightness,correction_applied\n"
    df = pd.DataFrame(records)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def check_model_artifacts(
    category: str = "bottle",
    seed: int = 42,
    weights_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Verify PatchCore memory bank and YOLO weights exist before loading models.

    Returns:
        Tuple of `(fatal_error, non_fatal_warning)`.
    """
    w_dir = Path(weights_dir) if weights_dir else (_REPO_ROOT / "weights" / "yolo")
    c_dir = Path(cache_dir) if cache_dir else (_REPO_ROOT / "results" / "cache" / "patchcore")

    split_hash = ""
    try:
        _, split_hash = load_split_with_hash(
            category=category, seed=int(seed), splits_dir=_REPO_ROOT / "splits", verify_hash=False
        )
    except FileNotFoundError:
        pass

    cfg_hash = compute_patchcore_config_hash(
        backbone_name="resnet18",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.10,
        num_neighbors=3,
        seed=int(seed),
        pretrained=True,
    )
    pc_cache_file = resolve_patchcore_cache_file(
        category=category,
        seed=int(seed),
        backbone_name="resnet18",
        coreset_sampling_ratio=0.10,
        split_hash=split_hash,
        model_cfg_hash=cfg_hash,
        cache_dir=c_dir,
    )
    if not pc_cache_file.exists():
        return (
            f"Missing PatchCore memory bank for '{category}' (seed={seed}) at `{pc_cache_file}`. "
            f"Run `python scripts/evaluate_patchcore.py --categories {category} --seeds {seed}` to build it.",
            None,
        )

    cat_yolo = yolo_weights_path(category, int(seed), weights_dir=w_dir)
    fallback_yolo = _REPO_ROOT / "yolov8n.pt"
    if not cat_yolo.exists() and not fallback_yolo.exists():
        return (
            f"Missing YOLO weights for '{category}' (seed={seed}) at `{cat_yolo}` and fallback `{fallback_yolo}`. "
            f"Run `python scripts/train_and_eval_yolo.py --categories {category} --seeds {seed}`.",
            None,
        )

    warning = None
    if not cat_yolo.exists() and fallback_yolo.exists():
        warning = (
            f"Fine-tuned YOLO weights `{cat_yolo.name}` not found; using base `{fallback_yolo.name}` fallback."
        )

    return None, warning


def decode_uploaded_image(uploaded_file: Any) -> Tuple[Optional[np.ndarray], Optional[str], str]:
    """Validate and decode an uploaded image file into an RGB uint8 array.

    Returns:
        Tuple of `(image_rgb, error_message, source_description)`.
    """
    if uploaded_file is None:
        return None, None, ""

    file_name = str(getattr(uploaded_file, "name", "upload"))
    ext = Path(file_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return (
            None,
            f"Unsupported file `{file_name}` (extension `{ext or 'none'}`). "
            "Please upload a PNG or JPG/JPEG image.",
            "",
        )

    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        pil_img = Image.open(uploaded_file).convert("RGB")
        return np.array(pil_img), None, f"Uploaded: {file_name}"
    except Exception as exc:
        return (
            None,
            f"Unsupported or unreadable image file `{file_name}`: {exc}",
            "",
        )


@st.cache_resource
def get_pipeline(category: str = "bottle", seed: int = 42) -> InspectionPipeline:
    """Load cached YOLO and PatchCore models without retraining."""
    return InspectionPipeline(category=category, seed=seed)


def main() -> None:
    st.set_page_config(
        page_title="OmniInspect-AI | Industrial Inspection Dashboard",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            html, body, [class*="css"] {
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            }
            .block-container {
                padding-top: 3.5rem;
                padding-bottom: 1.25rem;
            }
            .verdict-card {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
                padding: 0.9rem 1.1rem;
                margin-bottom: 0.9rem;
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                justify-content: space-between;
                gap: 0.85rem 1rem;
            }
            .verdict-main {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 0.75rem 1rem;
                flex: 1 1 320px;
                min-width: 0;
            }
            .verdict-scores {
                text-align: right;
                font-size: 0.88rem;
                color: #475569;
                white-space: nowrap;
            }
            .cond-card {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 0.65rem 0.75rem;
                margin-bottom: 0.5rem;
                font-size: 0.9rem;
                min-height: 118px;
            }
            .cond-card code {
                white-space: nowrap;
            }
            @media (max-width: 768px) {
                .block-container {
                    padding-left: 0.85rem;
                    padding-right: 0.85rem;
                }
                .verdict-scores {
                    text-align: left;
                    white-space: normal;
                    width: 100%;
                }
            }
            .verdict-badge {
                color: #FFFFFF;
                padding: 0.45rem 1.1rem;
                border-radius: 6px;
                font-weight: 700;
                font-size: 1.25rem;
                letter-spacing: 0.04em;
                display: inline-block;
                white-space: nowrap;
            }
            .neutral-alert {
                background-color: #F1F5F9;
                border: 1px solid #64748B;
                border-left: 4px solid #334155;
                color: #0F172A;
                padding: 0.7rem 1rem;
                border-radius: 6px;
                margin-bottom: 0.85rem;
                font-size: 0.95rem;
            }
            .legend-labels {
                display: flex;
                justify-content: space-between;
                font-size: 0.78rem;
                color: #475569;
                margin-top: 0.2rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "decision_history" not in st.session_state:
        st.session_state["decision_history"] = []
    if "inspection_records" not in st.session_state:
        st.session_state["inspection_records"] = []
    if "last_run_key" not in st.session_state:
        st.session_state["last_run_key"] = None
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_history_key" not in st.session_state:
        st.session_state["last_history_key"] = None

    settings = load_app_settings(category="bottle")

    # -----------------------------------------------------------------------
    # Sidebar: Image Source First, Thresholds & Simulation in Collapsed Advanced
    # -----------------------------------------------------------------------
    input_image_rgb: Optional[np.ndarray] = None
    input_source_desc = ""
    sample_rel_path = ""
    load_error: Optional[str] = None

    with st.sidebar:
        st.header("Inspection Input")
        category = st.selectbox(
            "Product Category",
            settings["available_categories"],
            index=0,
        )
        seed = st.selectbox(
            "Model Seed",
            settings["available_seeds"],
            index=0,
        )
        if category != "bottle":
            settings = load_app_settings(category=category)

        input_mode = st.radio(
            "Image Source",
            ["Preset Samples", "File Upload", "Camera Input"],
            index=0,
        )

        if input_mode == "Preset Samples":
            preset_map = {
                "bottle": {
                    "Clean Normal Bottle": "data/mvtec/bottle/test/good/000.png",
                    "Defective Bottle (Broken Large - Known)": "data/mvtec/bottle/test/broken_large/000.png",
                    "Defective Bottle (Contamination - Unknown)": "data/mvtec/bottle/test/contamination/000.png",
                    "Clean Normal Bottle (Sample 2)": "data/mvtec/bottle/test/good/001.png",
                },
                "hazelnut": {
                    "Clean Normal Hazelnut": "data/mvtec/hazelnut/test/good/000.png",
                    "Defective Hazelnut (Crack - Known)": "data/mvtec/hazelnut/test/crack/000.png",
                    "Defective Hazelnut (Hole - Unknown)": "data/mvtec/hazelnut/test/hole/000.png",
                    "Clean Normal Hazelnut (Sample 2)": "data/mvtec/hazelnut/test/good/001.png",
                },
                "tile": {
                    "Clean Normal Tile": "data/mvtec/tile/test/good/000.png",
                    "Defective Tile (Crack - Known)": "data/mvtec/tile/test/crack/000.png",
                    "Defective Tile (Oil - Unknown)": "data/mvtec/tile/test/oil/000.png",
                    "Clean Normal Tile (Sample 2)": "data/mvtec/tile/test/good/001.png",
                },
            }
            sample_options = preset_map.get(category, preset_map["bottle"])
            chosen_sample = st.selectbox("Sample Item", list(sample_options.keys()))
            sample_rel_path = sample_options[chosen_sample]
            sample_full_path = _REPO_ROOT / sample_rel_path

            if not sample_full_path.exists():
                load_error = f"Preset sample image not found: `{sample_rel_path}`."
            else:
                bgr = cv2.imread(str(sample_full_path))
                if bgr is None:
                    load_error = f"Could not decode preset sample image: `{sample_rel_path}`."
                else:
                    input_image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    input_source_desc = f"Preset: {chosen_sample}"

        elif input_mode == "File Upload":
            uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])
            if uploaded_file is None:
                st.caption("No image selected yet. Choose a PNG or JPG file above.")
            else:
                input_image_rgb, load_error, input_source_desc = decode_uploaded_image(uploaded_file)

        elif input_mode == "Camera Input":
            camera_file = st.camera_input("Capture Image")
            if camera_file is None:
                st.caption(
                    "No webcam frame captured yet. If no webcam is detected or camera permission is blocked, "
                    "switch Image Source to Preset Samples or File Upload."
                )
            else:
                try:
                    pil_img = Image.open(camera_file).convert("RGB")
                    input_image_rgb = np.array(pil_img)
                    input_source_desc = "Live Camera Capture"
                except Exception as exc:
                    load_error = f"Unsupported or unreadable webcam frame: {exc}"

        # Collapsed Advanced section for thresholds, shift simulation, and Phase 2 toggles
        with st.expander("Advanced", expanded=False):
            st.caption(f"Calibrated defaults loaded from `{settings['threshold_source']}`.")

            t_low_default = float(settings["t_low"])
            t_high_default = float(settings["t_high"])
            emb_default = float(settings["embedding_cutoff"])
            emb_max = max(0.40, round(emb_default * 2.0, 3))

            t_low = st.slider(
                "Accept Threshold (t_low)",
                min_value=0.05,
                max_value=0.80,
                value=float(np.clip(t_low_default, 0.05, 0.80)),
                step=0.01,
                format="%.3f",
                help="Fused scores <= t_low under nominal conditions route to ACCEPT.",
            )
            t_high = st.slider(
                "Reject Threshold (t_high)",
                min_value=0.20,
                max_value=0.99,
                value=float(np.clip(t_high_default, 0.20, 0.99)),
                step=0.01,
                format="%.3f",
                help="Fused scores >= t_high route to REJECT.",
            )
            if t_low >= t_high:
                st.warning("t_low should stay below t_high for a valid REVIEW band.")

            embedding_cutoff = st.slider(
                "Manifold Drift Cutoff (tau_emb)",
                min_value=0.010,
                max_value=emb_max,
                value=float(np.clip(emb_default, 0.010, emb_max)),
                step=0.005,
                format="%.3f",
                help="Embedding distance above this calibrated cutoff forces REVIEW.",
            )

            st.markdown("---")
            st.caption("Phase 2 Options")
            enable_correction = st.checkbox(
                "Enable Automatic Condition Correction",
                value=settings["correction_enabled_default"],
                help="Attempt bounded repair on mild/moderate degradation before inference.",
            )
            enable_feedback = st.checkbox(
                "Enable Adaptive Heatmap Explanations",
                value=settings["feedback_enabled_default"],
                help="Display-only quadrant recoloring from reviewer feedback (never alters decisions).",
            )

            st.markdown("---")
            st.caption("Optical Shift Simulation (Preset Samples)")
            sim_preset = st.selectbox(
                "Simulated Condition Shift",
                [
                    "None (Clean)",
                    "Dim Lighting (Gamma Level 2)",
                    "Severe Darkening (Brightness Level 4)",
                    "High Glare (Brightness x1.55)",
                    "Blur (Gaussian Level 2)",
                    "Custom Brightness",
                ],
                index=0,
            )
            custom_brightness = 1.0
            if sim_preset == "Custom Brightness":
                custom_brightness = st.slider("Brightness Factor", 0.15, 1.60, 1.0, 0.05)

            st.markdown("---")
            st.caption("Rolling Line Monitor")
            window_size = st.slider("Rolling Window Size (N)", 5, 50, 10, 5)
            alert_threshold = st.slider("Defect Rate Alert Limit", 0.05, 0.60, 0.20, 0.05, format="%.0f%%")

        # Apply simulated shift if preset is active
        if input_image_rgb is not None and input_mode == "Preset Samples":
            if sim_preset == "Dim Lighting (Gamma Level 2)":
                input_image_rgb = apply_shift(input_image_rgb, "gamma", 2, seed=settings["seed"])
                input_source_desc += " [Gamma L2]"
            elif sim_preset == "Severe Darkening (Brightness Level 4)":
                input_image_rgb = apply_shift(input_image_rgb, "brightness", 4, seed=settings["seed"])
                input_source_desc += " [Brightness L4]"
            elif sim_preset == "High Glare (Brightness x1.55)":
                input_image_rgb = apply_shift(input_image_rgb, {"brightness_factor": 1.55})
                input_source_desc += " [Glare x1.55]"
            elif sim_preset == "Blur (Gaussian Level 2)":
                input_image_rgb = apply_shift(input_image_rgb, "gaussian_blur", 2, seed=settings["seed"])
                input_source_desc += " [Blur L2]"
            elif sim_preset == "Custom Brightness" and custom_brightness != 1.0:
                input_image_rgb = apply_shift(input_image_rgb, {"brightness_factor": custom_brightness})
                input_source_desc += f" [Brightness x{custom_brightness:.2f}]"

    # -----------------------------------------------------------------------
    # Header & Pipeline Initialization
    # -----------------------------------------------------------------------
    st.markdown("### OmniInspect-AI Quality Inspection")

    artifact_error, artifact_warning = check_model_artifacts(category=category, seed=seed)
    if artifact_error is not None:
        st.error(artifact_error)
        return
    if artifact_warning is not None:
        st.warning(artifact_warning)

    try:
        pipeline = get_pipeline(category=category, seed=seed)
    except FileNotFoundError as exc:
        st.error(f"Missing model weights or PatchCore memory bank for `{category}` (seed={seed}): {exc}")
        return
    except Exception as exc:
        st.error(f"Could not initialize inspection pipeline for `{category}` (seed={seed}): {exc}")
        return

    if enable_feedback and st.session_state.get("feedback_needs_reload"):
        pipeline.reload_feedback_model()
        st.session_state["feedback_needs_reload"] = False

    # Rolling defect-rate alert banner (neutral styling; decision colors reserved for decisions)
    recent_history = st.session_state["decision_history"][-window_size:]
    rolling_rate = (
        sum(1 for d in recent_history if d == "REJECT") / len(recent_history)
        if recent_history
        else 0.0
    )
    alert_triggered = bool(recent_history and rolling_rate > alert_threshold)
    if alert_triggered:
        st.markdown(
            f'<div class="neutral-alert"><b>LINE ALERT:</b> Rolling reject rate is '
            f'<b>{rolling_rate * 100:.1f}%</b> over the last {len(recent_history)} items '
            f'(limit {alert_threshold * 100:.0f}%). Check production line calibration.</div>',
            unsafe_allow_html=True,
        )

    tab_inspect, tab_history = st.tabs(["Inspection", "History"])

    # -----------------------------------------------------------------------
    # TAB 1: Inspection View
    # -----------------------------------------------------------------------
    with tab_inspect:
        if load_error is not None:
            st.error(load_error)
            return

        if input_image_rgb is None:
            if input_mode == "Camera Input":
                st.info(
                    "No webcam image captured yet. Allow browser camera access and click Take Photo, "
                    "or if no webcam is available switch Image Source to Preset Samples or File Upload."
                )
            elif input_mode == "File Upload":
                st.info("No image uploaded yet. Upload a PNG or JPG/JPEG image in the sidebar to begin inspection.")
            else:
                st.info("No image selected yet. Choose a preset sample, upload a file, or capture from a webcam.")
            return

        # Cache inspection result so presentation widgets (opacity slider, feedback form, tabs)
        # do not rerun CPU inference or duplicate rolling history.
        img_hash = hashlib.sha256(np.ascontiguousarray(input_image_rgb).tobytes()).hexdigest()[:16]
        run_key = (
            category,
            int(seed),
            img_hash,
            round(t_low, 4),
            round(t_high, 4),
            round(embedding_cutoff, 4),
            bool(enable_correction),
            bool(enable_feedback),
        )

        if st.session_state["last_run_key"] != run_key or st.session_state["last_result"] is None:
            with st.spinner("Running inspection..."):
                result = pipeline.inspect(
                    image=input_image_rgb,
                    t_low=t_low,
                    t_high=t_high,
                    embedding_cutoff=embedding_cutoff,
                    enable_correction=enable_correction,
                    enable_feedback=enable_feedback,
                )
            st.session_state["last_run_key"] = run_key
            st.session_state["last_result"] = result

            history_key = (run_key, input_source_desc)
            if st.session_state["last_history_key"] != history_key:
                updated_hist, _, _ = update_rolling_decision_history(
                    st.session_state["decision_history"],
                    result.decision,
                    window_size=window_size,
                    alert_threshold=alert_threshold,
                )
                st.session_state["decision_history"] = updated_hist
                st.session_state["inspection_records"].append(
                    {
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        "source": input_source_desc,
                        "decision": result.decision,
                        "fused_score": round(float(result.fused_score), 4),
                        "detector_score": round(float(result.yolo_score), 4),
                        "patchcore_score": round(float(result.patchcore_score), 4),
                        "brightness": round(
                            float(result.condition_indicators.get("cond_mean_brightness", 0.0)), 4
                        ),
                        "correction_applied": ", ".join(result.applied_corrections) or "None",
                    }
                )
                st.session_state["last_history_key"] = history_key
        else:
            result = st.session_state["last_result"]

        # 1. TOP: Large Verdict + One-Sentence Reason + Recommended Action
        style = DECISION_STYLES.get(result.decision, DECISION_STYLES["REVIEW"])
        one_sentence_reason, recommended_action = format_verdict_summary(result)

        st.markdown(
            f'<div class="verdict-card" style="border-left: 6px solid {style["color"]};">'
            f'  <div class="verdict-main">'
            f'    <span class="verdict-badge" style="background-color: {style["color"]};">{style["label"]}</span>'
            f'    <div>'
            f'      <div style="font-size: 1.02rem; font-weight: 600; color: #111827;">{one_sentence_reason}</div>'
            f'      <div style="font-size: 0.92rem; color: #334155; margin-top: 0.15rem;">{recommended_action}</div>'
            f'    </div>'
            f'  </div>'
            f'  <div class="verdict-scores">'
            f'    <div>Fused Score: <b>{result.fused_score:.3f}</b></div>'
            f'    <div>Detector: <b>{result.yolo_score:.3f}</b> | PatchCore: <b>{result.patchcore_score:.3f}</b></div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 2. MIDDLE: Equal-Size Original + Boxes beside Anomaly Heatmap with Legend & Opacity Slider
        active_base_img = result.corrected_image if result.corrected_image is not None else input_image_rgb
        ctrl_cols = st.columns([1.2, 1.8])
        with ctrl_cols[0]:
            opacity = st.slider(
                "Heatmap Opacity",
                min_value=0.0,
                max_value=1.0,
                value=0.45,
                step=0.05,
                help="Adjusts display blending only; scores and decisions never change.",
            )
        with ctrl_cols[1]:
            if enable_feedback and result.feedback_active and result.adapted_anomaly_map is not None:
                heatmap_mode = st.radio(
                    "Heatmap View (Display Only)",
                    ["Original Heatmap", "Adapted Heatmap"],
                    horizontal=True,
                )
            else:
                heatmap_mode = "Original Heatmap"
                if enable_feedback and not result.feedback_active:
                    st.caption(
                        f"Adaptive heatmap inactive ({pipeline.feedback_model.cold_start_reason or 'cold start'}); "
                        "showing original PatchCore heatmap."
                    )

        img_cols = st.columns(2)
        with img_cols[0]:
            st.markdown("**Original Image & Defect Boxes**")
            box_caption = (
                f"{len(result.yolo_boxes)} box(es): {', '.join(result.yolo_classes)} "
                f"(max detector score {result.yolo_score:.3f})"
                if result.yolo_boxes
                else f"No known defect boxes (detector score {result.yolo_score:.3f})"
            )
            st.image(result.annotated_yolo_image, caption=box_caption, width="stretch")

        with img_cols[1]:
            st.markdown(f"**Anomaly Heatmap ({heatmap_mode})**")
            chosen_map = (
                result.adapted_anomaly_map
                if heatmap_mode == "Adapted Heatmap" and result.adapted_anomaly_map is not None
                else result.raw_anomaly_map
            )
            blended_heatmap = render_blended_heatmap(active_base_img, chosen_map, opacity=opacity)
            st.image(
                blended_heatmap,
                caption=f"PatchCore surface score: {result.patchcore_score:.3f} (uncalibrated distance)",
                width="stretch",
            )
            st.image(build_heatmap_legend_image(), width="stretch")
            st.markdown(
                '<div class="legend-labels"><span>Low (Nominal)</span><span>Moderate</span><span>High (Anomalous)</span></div>',
                unsafe_allow_html=True,
            )

        # 3. BELOW: Condition Readings with Calibrated Normal Ranges and Explicit Status Marks
        st.markdown("#### Optical Condition Readings")
        cond_rows = build_condition_rows(
            condition_indicators=result.condition_indicators,
            nominal_ranges=settings["nominal_ranges"],
            embedding_cutoff=embedding_cutoff,
        )
        cond_cols = st.columns(len(cond_rows))
        for col, row in zip(cond_cols, cond_rows):
            with col:
                status_badge = "<b>Out of range</b>" if row["Status"] == "Out of range" else "Normal"
                st.markdown(
                    f'<div class="cond-card">'
                    f'  <div style="font-weight: 600; color: #111827;">{row["Condition"]}</div>'
                    f'  <div style="margin-top: 0.25rem;">Value: <code>{row["Measured"]}</code></div>'
                    f'  <div>Normal range: <code>{row["Normal Range"]}</code></div>'
                    f'  <div style="margin-top: 0.2rem;">Status: {status_badge}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Optional compact drawers for Feature 2 repair details and Feature 1 REVIEW feedback
        if enable_correction and result.before_conditions is not None:
            with st.expander(
                f"Condition Correction Details (Severity: {result.correction_severity.upper()}, "
                f"Steps: {', '.join(result.applied_corrections) if result.applied_corrections else 'None'})",
                expanded=False,
            ):
                if result.corrected_image is not None:
                    c_pair = st.columns(2)
                    with c_pair[0]:
                        st.image(input_image_rgb, caption="Before Correction", width="stretch")
                    with c_pair[1]:
                        st.image(result.corrected_image, caption="After Correction", width="stretch")
                elif result.correction_severity == "severe":
                    st.write("Severe optical degradation bypassed automatic correction and routed directly to REVIEW.")

        if result.decision == "REVIEW":
            with st.expander("Reviewer Heatmap Feedback (4x4 Quadrant Grid)", expanded=False):
                st.caption(
                    f"Display-only annotations saved to `{pipeline.feedback_store_path}`. "
                    "Feedback never modifies fused scores or triage decisions."
                )
                grid_size = pipeline.feedback_grid_size
                gridded = draw_quadrant_grid_overlay(
                    render_blended_heatmap(active_base_img, result.raw_anomaly_map, opacity=opacity),
                    grid_size=grid_size,
                )
                fb_cols = st.columns([1, 1.5])
                with fb_cols[0]:
                    st.image(gridded, caption="Quadrant Reference Q(row, col)", width="stretch")
                with fb_cols[1]:
                    with st.form("reviewer_feedback_form"):
                        reviewer_id = st.text_input("Reviewer ID (optional)", value="inspector_1")
                        label_map = {"Leave (0)": 0, "Remove (-1)": -1, "Emphasize (+1)": 1}
                        choices = list(label_map.keys())
                        selected: List[int] = []
                        for r in range(grid_size):
                            q_cols = st.columns(grid_size)
                            for c in range(grid_size):
                                with q_cols[c]:
                                    pick = st.selectbox(
                                        f"Q({r},{c})",
                                        choices,
                                        index=0,
                                        key=f"fb_q_{r}_{c}",
                                    )
                                    selected.append(label_map[pick])

                        submitted = st.form_submit_button("Submit feedback")
                        if submitted:
                            try:
                                store = FeedbackStore(
                                    store_path=pipeline.feedback_store_path,
                                    grid_size=grid_size,
                                )
                                image_id = sample_rel_path if input_mode == "Preset Samples" else input_source_desc
                                recs = [
                                    {
                                        "image_id": image_id,
                                        "quadrant_idx": idx,
                                        "row": idx // grid_size,
                                        "col": idx % grid_size,
                                        "label": int(lbl),
                                        "reviewer_id": reviewer_id.strip() or "anonymous",
                                        "split": "review",
                                    }
                                    for idx, lbl in enumerate(selected)
                                ]
                                written = store.append(recs, is_simulated=False)
                                st.success(f"Saved {written} quadrant feedback records for `{image_id}`.")
                            except Exception as exc:
                                st.error(f"Could not save feedback: {exc}")

    # -----------------------------------------------------------------------
    # TAB 2: History & Export
    # -----------------------------------------------------------------------
    with tab_history:
        st.markdown("#### Inspection History & Line Monitoring")
        hist = st.session_state["decision_history"]
        records = st.session_state["inspection_records"]

        stat_cols = st.columns(3)
        with stat_cols[0]:
            st.metric("Window Count", f"{len(recent_history)} / {window_size}")
        with stat_cols[1]:
            st.metric("Rolling Reject Rate", f"{rolling_rate * 100:.1f}%")
        with stat_cols[2]:
            st.metric("Alert Status", "TRIGGERED" if alert_triggered else "Normal")

        if alert_triggered:
            st.markdown(
                f'<div class="neutral-alert"><b>ALERT:</b> Rolling reject rate '
                f'({rolling_rate * 100:.1f}%) exceeds configured limit ({alert_threshold * 100:.0f}%).</div>',
                unsafe_allow_html=True,
            )

        if records:
            df_hist = pd.DataFrame(records[::-1])
            st.dataframe(df_hist, width="stretch", hide_index=True)
            btn_cols = st.columns([1, 1, 4])
            with btn_cols[0]:
                st.download_button(
                    label="Download CSV",
                    data=format_history_csv(records),
                    file_name="omniinspect_history.csv",
                    mime="text/csv",
                )
            with btn_cols[1]:
                if st.button("Reset History"):
                    st.session_state["decision_history"] = []
                    st.session_state["inspection_records"] = []
                    st.session_state["last_history_key"] = None
                    st.rerun()
        else:
            st.info("No inspections recorded in this session yet.")


if __name__ == "__main__":
    main()
