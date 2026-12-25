"""OmniInspect-AI: Industrial Multimodal Inspection & Triage Dashboard.

Streamlit application providing:
1. Real-time image upload or live camera capture
2. Dual-branch execution: YOLO known defect detection + PatchCore surface anomaly heatmap
3. Environmental condition assessment (luminance, contrast, focus blur, manifold drift)
4. Condition-aware adaptive multimodal fusion
5. 3-way triage (ACCEPT / REJECT / REVIEW) with plain-language explanation
6. Rolling window defect rate monitoring with automatic warning banner alerts
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.app.inspector import InspectionPipeline, update_rolling_decision_history
from src.shifts import brightness


# Page configuration
st.set_page_config(
    page_title="OmniInspect-AI | Industrial Inspection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .badge-accept {
        background-color: #d1fae5;
        color: #065f46;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.4rem;
        display: inline-block;
        border: 2px solid #10b981;
    }
    .badge-reject {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.4rem;
        display: inline-block;
        border: 2px solid #ef4444;
    }
    .badge-review {
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.4rem;
        display: inline-block;
        border: 2px solid #f59e0b;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline(category: str = "bottle", seed: int = 42) -> InspectionPipeline:
    """Load cached YOLO and PatchCore models without retraining."""
    return InspectionPipeline(category=category, seed=seed)


def main() -> None:
    st.markdown('<div class="main-title">🔍 OmniInspect-AI Inspection Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Hybrid Edge Inspection under Illumination Shift: '
        '<b>YOLO Detection + PatchCore Anomaly Branch + Condition-Aware Triage</b></div>',
        unsafe_allow_html=True,
    )

    # Initialize session state for rolling window history
    if "decision_history" not in st.session_state:
        st.session_state["decision_history"] = []

    # -----------------------------------------------------------------------
    # Sidebar Controls & Alert Configuration
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Triage & Alert Settings")

        st.subheader("Inspection Target")
        category = st.selectbox("Category", ["bottle", "hazelnut", "tile"], index=0)
        seed = st.selectbox("Model Seed", [42, 123, 456], index=0)

        st.subheader("Decision Thresholds")
        t_low = st.slider(
            "Accept Threshold (t_low)",
            min_value=0.05,
            max_value=0.80,
            value=0.35,
            step=0.05,
            help="Scores below t_low under clean lighting are automatically accepted.",
        )
        t_high = st.slider(
            "Reject Threshold (t_high)",
            min_value=0.20,
            max_value=0.99,
            value=0.65,
            step=0.05,
            help="Scores at or above t_high are automatically rejected.",
        )
        embedding_cutoff = st.slider(
            "Condition Manifold Cutoff",
            min_value=0.010,
            max_value=0.200,
            value=0.065,
            step=0.005,
            format="%.3f",
            help="Embedding distance threshold beyond which optical shift forces REVIEW.",
        )

        st.markdown("---")
        st.subheader("🚨 Rolling Defect Rate Alert")
        window_size = st.slider(
            "Rolling Window Size (N)",
            min_value=5,
            max_value=50,
            value=10,
            step=5,
            help="Number of recent inspections in the monitoring window.",
        )
        alert_threshold = st.slider(
            "Defect Rate Alert Threshold",
            min_value=0.05,
            max_value=0.60,
            value=0.20,
            step=0.05,
            format="%.0f%%",
            help="Triggers factory warning banner when rolling defect rate exceeds this value.",
        )

        # Show current rolling status in sidebar
        hist = st.session_state["decision_history"]
        if hist:
            recent = hist[-window_size:]
            rej_count = sum(1 for d in recent if d == "REJECT")
            current_rate = rej_count / len(recent)
            st.metric("Window Decisions", f"{len(recent)}/{window_size}")
            st.metric("Current Defect Rate", f"{current_rate*100:.1f}%")

            # Recent decision badges
            st.write("Recent Window:")
            badges_str = " ".join([
                f"`{d}`" for d in recent
            ])
            st.write(badges_str)
        else:
            st.info("No decisions recorded yet.")

        if st.button("🗑️ Reset Decision History"):
            st.session_state["decision_history"] = []
            st.rerun()

    # -----------------------------------------------------------------------
    # Rolling Defect-Rate Alert Banner (Top of page)
    # -----------------------------------------------------------------------
    recent_history = st.session_state["decision_history"][-window_size:]
    if recent_history:
        current_def_rate = sum(1 for d in recent_history if d == "REJECT") / len(recent_history)
        if current_def_rate > alert_threshold:
            st.error(
                f"🚨 **HIGH DEFECT RATE ALERT**: The rolling defect rate is **{current_def_rate*100:.1f}%** "
                f"(exceeding the alert threshold of **{alert_threshold*100:.0f}%** over the last {len(recent_history)} parts)! "
                f"Halting high-speed line or requesting supervisor verification."
            )

    # -----------------------------------------------------------------------
    # Image Input Selection
    # -----------------------------------------------------------------------
    pipeline = get_pipeline(category=category, seed=seed)

    input_mode = st.radio(
        "Select Inspection Source",
        ["Preset Samples", "File Upload", "Camera Input"],
        horizontal=True,
    )

    input_image_rgb: Optional[np.ndarray] = None
    input_source_desc = ""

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
        chosen_sample = st.selectbox("Choose Sample Item", list(sample_options.keys()))
        sample_rel_path = sample_options[chosen_sample]
        sample_full_path = _REPO_ROOT / sample_rel_path

        if sample_full_path.exists():
            bgr = cv2.imread(str(sample_full_path))
            if bgr is not None:
                input_image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                input_source_desc = f"Preset: {chosen_sample}"

        # Interactive illumination shift toggle for easy verification
        st.markdown("**Interactive Environmental Shift Simulation:**")
        sim_cols = st.columns(3)
        with sim_cols[0]:
            apply_darken = st.checkbox("Apply Severe Darkening (Shift Level 4)", value=False)
        with sim_cols[1]:
            apply_glare = st.checkbox("Apply Severe Glare / Brightness", value=False)
        with sim_cols[2]:
            custom_dim = st.slider("Fine Brightness Factor", 0.10, 1.50, 1.0, 0.05)

        if input_image_rgb is not None:
            if apply_darken:
                input_image_rgb = brightness(input_image_rgb, factor=0.25)
                input_source_desc += " [Severely Darkened]"
            elif apply_glare:
                input_image_rgb = brightness(input_image_rgb, factor=1.55)
                input_source_desc += " [Severe Glare]"
            elif custom_dim != 1.0:
                input_image_rgb = brightness(input_image_rgb, factor=custom_dim)
                input_source_desc += f" [Brightness x{custom_dim:.2f}]"

    elif input_mode == "File Upload":
        uploaded_file = st.file_uploader("Upload Inspection Image", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            pil_img = Image.open(uploaded_file).convert("RGB")
            input_image_rgb = np.array(pil_img)
            input_source_desc = f"Uploaded: {uploaded_file.name}"

    elif input_mode == "Camera Input":
        camera_file = st.camera_input("Capture Live Inspection Item")
        if camera_file is not None:
            pil_img = Image.open(camera_file).convert("RGB")
            input_image_rgb = np.array(pil_img)
            input_source_desc = "Live Camera Capture"

    # -----------------------------------------------------------------------
    # Run Multimodal Inspection
    # -----------------------------------------------------------------------
    if input_image_rgb is None:
        st.info("👈 Please select a preset sample, upload an image, or use the camera to begin inspection.")
        return

    with st.spinner("Executing YOLO detector, PatchCore anomaly branch, and condition-aware triage..."):
        result = pipeline.inspect(
            image=input_image_rgb,
            t_low=t_low,
            t_high=t_high,
            embedding_cutoff=embedding_cutoff,
        )

    # Update rolling history
    updated_hist, new_def_rate, alert_flag = update_rolling_decision_history(
        st.session_state["decision_history"],
        result.decision,
        window_size=window_size,
        alert_threshold=alert_threshold,
    )
    st.session_state["decision_history"] = updated_hist

    # -----------------------------------------------------------------------
    # Decision Banner & Rationale Display
    # -----------------------------------------------------------------------
    st.markdown("---")
    badge_class = {
        "ACCEPT": "badge-accept",
        "REJECT": "badge-reject",
        "REVIEW": "badge-review",
    }.get(result.decision, "badge-review")

    icon = {"ACCEPT": "✅", "REJECT": "❌", "REVIEW": "⚠️"}.get(result.decision, "ℹ️")

    st.markdown(
        f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 1rem;">'
        f'  <div><span class="{badge_class}">{icon} {result.decision}</span></div>'
        f'  <div style="font-size: 1.15rem; font-weight: 600; color: #374151;">'
        f'    Decision Confidence: <b>{result.confidence*100:.1f}%</b> | Fused Score: <b>{result.fused_score:.3f}</b>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Plain-language explanation box
    if result.decision == "ACCEPT":
        st.success(f"**Inspection Rationale:** {result.reason}")
    elif result.decision == "REJECT":
        st.error(f"**Inspection Rationale:** {result.reason}")
    else:
        st.warning(f"**Inspection Rationale:** {result.reason}")

    # -----------------------------------------------------------------------
    # Multi-Panel Visual Inspection
    # -----------------------------------------------------------------------
    st.markdown("### 🖼️ Multimodal Inspection Overlays")
    cols = st.columns(3)

    with cols[0]:
        st.subheader("1. YOLO Defect Branch")
        st.image(
            result.annotated_yolo_image,
            caption=f"Detections: {len(result.yolo_boxes)} boxes (Max Conf: {result.yolo_score*100:.1f}%)",
            use_container_width=True,
        )
        if result.yolo_boxes:
            for b_idx, (b, cls_name) in enumerate(zip(result.yolo_boxes, result.yolo_classes)):
                st.caption(f"Box {b_idx+1}: `{cls_name}` at `{[int(x) for x in b]}`")
        else:
            st.caption("No known defect boxes detected.")

    with cols[1]:
        st.subheader("2. PatchCore Anomaly Heatmap")
        st.image(
            result.anomaly_heatmap_overlay,
            caption=f"Surface Heatmap Overlay (Score: {result.patchcore_score:.3f})",
            use_container_width=True,
        )
        st.caption("Warm colors (red/orange) indicate anomalous feature drift against nominal memory bank.")

    with cols[2]:
        st.subheader("3. Condition Indicators")
        c_ind = result.condition_indicators
        mean_b = c_ind.get("cond_mean_brightness", 0.5)
        contrast = c_ind.get("cond_contrast", 0.2)
        lap_var = c_ind.get("cond_blur_laplacian_var", 100.0)
        emb_dist = c_ind.get("embedding_distance", 0.0)

        # Visual indicator cards
        st.metric(
            label="Luminance (Brightness)",
            value=f"{mean_b:.2f}",
            delta="Normal" if 0.25 <= mean_b <= 0.85 else "Severe Shift!",
            delta_color="normal" if 0.25 <= mean_b <= 0.85 else "inverse",
        )
        st.metric(
            label="Contrast (Std Dev)",
            value=f"{contrast:.2f}",
            delta="Adequate" if contrast >= 0.10 else "Low Contrast",
        )
        st.metric(
            label="Focus Measure (Laplacian)",
            value=f"{lap_var:.1f}",
            delta="Sharp" if lap_var >= 50.0 else "Blurry!",
            delta_color="normal" if lap_var >= 50.0 else "inverse",
        )
        st.metric(
            label="Manifold Distance",
            value=f"{emb_dist:.4f}",
            delta=f"<= {embedding_cutoff:.3f}" if emb_dist <= embedding_cutoff else f"OOD Shift (> {embedding_cutoff:.3f})",
            delta_color="normal" if emb_dist <= embedding_cutoff else "inverse",
        )

    # -----------------------------------------------------------------------
    # Detailed Telemetry Table
    # -----------------------------------------------------------------------
    with st.expander("📊 Technical Inspection Telemetry", expanded=False):
        t_data = {
            "Metric": [
                "Inspection Source",
                "Final Decision",
                "Decision Confidence",
                "Combined Fused Score",
                "YOLO Max Detection Conf",
                "PatchCore Raw Score",
                "Mean Brightness",
                "Contrast",
                "Focus Measure",
                "Embedding Distance to Normal",
                "Condition Cutoff",
            ],
            "Value": [
                input_source_desc,
                result.decision,
                f"{result.confidence*100:.2f}%",
                f"{result.fused_score:.4f}",
                f"{result.yolo_score*100:.2f}%",
                f"{result.patchcore_score:.4f}",
                f"{mean_b:.4f}",
                f"{contrast:.4f}",
                f"{lap_var:.2f}",
                f"{emb_dist:.4f}",
                f"{embedding_cutoff:.4f}",
            ],
        }
        st.dataframe(t_data, use_container_width=True)


if __name__ == "__main__":
    main()

