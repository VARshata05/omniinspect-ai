"""Evaluate Feature 2: Automatic image-condition correction before inference.

Runs InspectionPipeline across shift Levels 0 to 4 on the held-out TEST split
only, comparing condition correction OFF vs ON.

Strict zero-leakage protocol:
- Fusion model and 3-way triage thresholds (t_low, t_high, tau_emb) are fitted
  and calibrated strictly on validation rows (`split == 'val'`) from
  `results/feature_table.parquet` (or val split), never on test images.
- Evaluation runs strictly on test-split images (`split == 'test'`).

Outputs:
- results/correction_eval.csv
- results/figures/correction_before_after.png
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from src.app.inspector import InspectionPipeline, InspectionResult
from src.feature_table import build_row
from src.fusion import LogisticRegressionBranchConditionFusion
from src.shifts import apply_shift
from src.triage import TriagePolicy, compute_triage_metrics
from src.utils.artifacts import feature_table_path as seeded_feature_table_path, load_split_with_hash


def _load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or (_REPO_ROOT / "configs" / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _calibrate_on_val(
    category: str,
    feature_table_path: Path,
    cfg: Dict[str, Any],
) -> Tuple[LogisticRegressionBranchConditionFusion, TriagePolicy, np.ndarray, np.ndarray]:
    """Fit fusion model and triage policy strictly on validation rows."""
    if not feature_table_path.exists():
        raise FileNotFoundError(
            f"Feature table not found at {feature_table_path}. "
            "Run scripts/build_feature_table.py first."
        )

    df = pq.read_table(str(feature_table_path)).to_pandas()
    df = df[df["category"] == category].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    val_imgs = set(val_df["image_id"].unique())
    test_imgs = set(test_df["image_id"].unique())
    assert val_imgs.isdisjoint(test_imgs), "Data leakage detected between val and test!"

    val_clean = val_df[val_df["shift_level"] == 0].copy()
    seed = int(cfg["system"]["seed"])
    triage_cfg = cfg.get("triage", {})

    fusion_model = LogisticRegressionBranchConditionFusion(seed=seed)
    fusion_model.fit(val_df)
    tau = fusion_model.calibrate_operating_point(val_clean)

    val_scores = fusion_model.predict_score(val_df)
    policy = TriagePolicy(
        max_accepted_defect_rate=float(triage_cfg.get("max_accepted_defect_rate", 0.02)),
        min_rejected_precision=float(triage_cfg.get("min_rejected_precision", 0.90)),
        embedding_cutoff_percentile=float(triage_cfg.get("embedding_cutoff_percentile", 95.0)),
        operating_threshold=tau,
    )
    policy.calibrate(val_df, val_scores, operating_threshold=tau)

    # Normal-val reference arrays (no test data)
    good_clean = val_clean[val_clean["label"] == "good"]
    nv_scores = good_clean["pc_score_raw"].values.astype(np.float32)
    return fusion_model, policy, nv_scores


def _result_to_row(
    item: Dict[str, Any],
    category: str,
    seed: int,
    shift_name: str,
    level: int,
    active_image: np.ndarray,
    res: InspectionResult,
    pipeline: InspectionPipeline,
) -> Dict[str, Any]:
    """Convert an InspectionResult into the 25-column feature row schema."""
    yolo_pred = {
        "boxes": res.yolo_boxes,
        "classes": res.yolo_classes,
        "confidences": [res.yolo_score] * len(res.yolo_boxes) if res.yolo_boxes else [],
        "max_confidence": res.yolo_score,
    }
    pc_pred = {
        "image_score": res.patchcore_score,
        "anomaly_map": (
            res.raw_anomaly_map
            if res.raw_anomaly_map is not None
            else np.zeros(active_image.shape[:2], dtype=np.float32)
        ),
        "global_embedding": np.zeros(384, dtype=np.float32),
    }
    nv_scores = (
        pipeline.normal_val_scores
        if pipeline.normal_val_scores is not None
        else np.array([1.3], dtype=np.float32)
    )
    row = build_row(
        image_id=item["image"],
        split="test",
        category=category,
        seed=seed,
        label="defective" if int(item.get("label", 0)) == 1 else "good",
        defect_type=item.get("defect_type", "good"),
        novelty=item.get("novelty", "good"),
        shift_name=shift_name,
        shift_level=level,
        image=active_image,
        yolo_pred=yolo_pred,
        pc_pred=pc_pred,
        normal_val_scores=nv_scores,
        normal_val_embeddings=pipeline.normal_val_embeddings,
    )
    # Use the pipeline's k=3 embedding distance (consistent with InspectionPipeline & TriagePolicy)
    row["pc_knn_dist_to_normal"] = float(res.condition_indicators.get("embedding_distance", 0.0))
    return row


def plot_correction_comparison(df: pd.DataFrame, output_path: Path) -> Path:
    """Save grouped before/after bar chart matching the style of ablation_condition_features.png."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    agg = df.groupby(["shift_level", "setting"], as_index=False)[
        ["review_rate", "defect_escape_rate", "f1", "coverage"]
    ].mean()

    levels = sorted(agg["shift_level"].unique())
    x = np.arange(len(levels))
    bar_width = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panels = [
        ("review_rate", "REVIEW Rate (Lower = Fewer Manual Escalations)", "REVIEW Rate"),
        ("coverage", "Automation Coverage (1 - REVIEW Rate)", "Coverage"),
        ("f1", "Defect Detection F1 Score", "F1 Score"),
    ]

    for ax, (col, title, ylabel) in zip(axes, panels):
        off_vals = [
            float(agg[(agg["shift_level"] == lv) & (agg["setting"] == "OFF")][col].mean())
            for lv in levels
        ]
        on_vals = [
            float(agg[(agg["shift_level"] == lv) & (agg["setting"] == "ON")][col].mean())
            for lv in levels
        ]

        r1 = ax.bar(
            x - bar_width / 2,
            off_vals,
            bar_width,
            label="Correction OFF",
            color="#d62728",
            alpha=0.85,
            edgecolor="black",
        )
        r2 = ax.bar(
            x + bar_width / 2,
            on_vals,
            bar_width,
            label="Correction ON",
            color="#17becf",
            alpha=0.85,
            edgecolor="black",
        )

        for rects in (r1, r2):
            for rect in rects:
                h = rect.get_height()
                ax.annotate(
                    f"{h * 100:.1f}%",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Shift Severity Level (0=Clean, 4=Max)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Lvl {lv}" for lv in levels], fontsize=9, fontweight="bold")
        ax.set_ylim(0.0, 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=9, loc="best")

    plt.suptitle(
        "OmniInspect-AI Feature 2: Condition Correction OFF vs ON (Real MVTec AD Bottle Test Split)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def evaluate_condition_correction(
    category: str = "bottle",
    seed: Optional[int] = None,
    shifts: Optional[List[str]] = None,
    levels: Optional[List[int]] = None,
    embedding_cutoff: Optional[float] = None,
    output_csv: Optional[Path] = None,
    output_chart: Optional[Path] = None,
) -> pd.DataFrame:
    """Run shift-level evaluation of condition correction OFF vs ON on test split only."""
    cfg = _load_config()
    resolved_seed = int(seed if seed is not None else cfg["system"]["seed"])
    split_data, _ = load_split_with_hash(
        category=category,
        seed=resolved_seed,
        splits_dir=_REPO_ROOT / "splits",
        verify_hash=True,
    )

    # Strict zero-leakage: evaluate ONLY on test split
    test_items: List[Dict[str, Any]] = split_data.get("test", [])
    val_images = {x["image"] for x in split_data.get("val", [])}
    test_images = {x["image"] for x in test_items}
    assert val_images.isdisjoint(test_images), "Data leakage between val and test splits!"

    seeded_ft = seeded_feature_table_path(
        category=category, seed=resolved_seed, results_dir=_REPO_ROOT / "results"
    )
    ft_file = seeded_ft if seeded_ft.exists() else (_REPO_ROOT / "results" / "feature_table.parquet")
    fusion_model, policy, _ = _calibrate_on_val(
        category=category,
        feature_table_path=ft_file,
        cfg=cfg,
    )

    pipeline = InspectionPipeline(category=category, seed=resolved_seed)
    # Use InspectionPipeline's default embedding_cutoff (0.25) unless overridden,
    # keeping policy.embedding_cutoff consistent with InspectionPipeline.
    emb_cutoff = float(embedding_cutoff) if embedding_cutoff is not None else 0.25
    policy.embedding_cutoff = emb_cutoff

    if shifts is None:
        shifts = sorted(cfg["shifts"]["severity_levels"].keys())
    if levels is None:
        levels = [0, 1, 2, 3, 4]

    # Load clean test RGB images once
    clean_images: Dict[str, np.ndarray] = {}
    for item in test_items:
        bgr = cv2.imread(str(_REPO_ROOT / item["image"]))
        if bgr is not None:
            clean_images[item["image"]] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    records: List[Dict[str, Any]] = []
    # Cache Level 0 results since Level 0 is identical across all shift names
    level0_cache: Dict[str, Dict[str, Any]] = {}

    for shift_name in shifts:
        for level in levels:
            for setting_label, enable_corr in [("OFF", False), ("ON", True)]:
                if level == 0 and setting_label in level0_cache:
                    cached = dict(level0_cache[setting_label])
                    cached["shift_name"] = shift_name
                    records.append(cached)
                    continue

                rows_for_scoring: List[Dict[str, Any]] = []
                safety_forced: List[bool] = []
                corrected_count = 0
                y_true: List[int] = []
                novelty: List[str] = []

                for item in test_items:
                    img_id = item["image"]
                    orig_rgb = clean_images[img_id]
                    shifted_rgb = apply_shift(orig_rgb, shift_name, level, seed=resolved_seed)

                    res = pipeline.inspect(
                        image=shifted_rgb,
                        t_low=policy.t_low,
                        t_high=policy.t_high,
                        embedding_cutoff=emb_cutoff,
                        enable_correction=enable_corr,
                    )
                    active_img = res.corrected_image if res.corrected_image is not None else shifted_rgb
                    if res.applied_corrections:
                        corrected_count += 1

                    row = _result_to_row(
                        item=item,
                        category=category,
                        seed=resolved_seed,
                        shift_name=shift_name,
                        level=level,
                        active_image=active_img,
                        res=res,
                        pipeline=pipeline,
                    )
                    rows_for_scoring.append(row)
                    s_flags = res.correction_safety_flags or {}
                    forced = bool(
                        s_flags.get("severe_bypass")
                        or s_flags.get("still_non_nominal")
                        or s_flags.get("embedding_distance_increased")
                        or s_flags.get("similarity_guard_failed")
                    )
                    safety_forced.append(forced)
                    y_true.append(1 if int(item.get("label", 0)) == 1 else 0)
                    novelty.append(item.get("novelty", "good"))

                df_eval = pd.DataFrame(rows_for_scoring)
                scores = fusion_model.predict_score(df_eval)
                dists = df_eval["pc_knn_dist_to_normal"].values

                # Apply calibrated TriagePolicy with embedding cutoff, then enforce Feature 2 safety overrides
                decisions = policy.predict(scores, embedding_distances=dists, enable_review=True)
                # Also enforce calibrated k=3 emb_cutoff for pipeline consistency
                decisions[dists > emb_cutoff] = "REVIEW"
                for idx, is_forced in enumerate(safety_forced):
                    if is_forced:
                        decisions[idx] = "REVIEW"

                y_arr = np.asarray(y_true, dtype=int)
                nov_arr = np.asarray(novelty, dtype=object)
                t_metrics = compute_triage_metrics(y_arr, decisions, nov_arr)

                preds_bin = (scores >= fusion_model.operating_threshold).astype(int)
                f1_val = float(f1_score(y_arr, preds_bin, zero_division=0))

                rec = {
                    "category": category,
                    "shift_name": shift_name,
                    "shift_level": int(level),
                    "setting": setting_label,
                    "num_images": len(test_items),
                    "num_corrected": corrected_count,
                    "review_rate": t_metrics["review_rate"],
                    "coverage": t_metrics["coverage"],
                    "defect_escape_count": t_metrics["missed_defects_count"],
                    "defect_escape_rate": t_metrics["missed_defects_rate"],
                    "false_reject_rate": t_metrics["false_rejects_rate"],
                    "f1": f1_val,
                    "unknown_caught": t_metrics["unknown_defect_recall_caught"],
                    "embedding_cutoff": emb_cutoff,
                }
                records.append(rec)
                if level == 0:
                    level0_cache[setting_label] = dict(rec)

    out_df = pd.DataFrame(records)

    csv_path = output_csv or (_REPO_ROOT / "results" / "correction_eval.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(csv_path, index=False)

    chart_path = output_chart or (_REPO_ROOT / "results" / "figures" / "correction_before_after.png")
    plot_correction_comparison(out_df, chart_path)

    return out_df


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Feature 2 automatic image-condition correction (OFF vs ON)."
    )
    parser.add_argument("--category", default="bottle", help="MVTec category (default: bottle).")
    parser.add_argument("--seed", type=int, default=None, help="Split/model seed (default: config seed).")
    parser.add_argument(
        "--shifts",
        nargs="+",
        default=None,
        help="Optional subset of shift names (default: all 6 shifts from config).",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Shift severity levels to evaluate (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--output-csv",
        default=str(_REPO_ROOT / "results" / "correction_eval.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--output-chart",
        default=str(_REPO_ROOT / "results" / "figures" / "correction_before_after.png"),
        help="Output bar chart path.",
    )
    args = parser.parse_args()

    df = evaluate_condition_correction(
        category=args.category,
        seed=args.seed,
        shifts=args.shifts,
        levels=args.levels,
        output_csv=Path(args.output_csv),
        output_chart=Path(args.output_chart),
    )

    summary = df.groupby(["shift_level", "setting"], as_index=False)[
        ["review_rate", "defect_escape_rate", "f1", "coverage"]
    ].mean()

    print("\n" + "=" * 86)
    print(f"OmniInspect-AI Feature 2 Evaluation ({args.category.upper()} - Real MVTec AD Test Split)")
    print("=" * 86)
    print(f"{'Level':<7} | {'Setting':<7} | {'REVIEW Rate':<12} | {'Defect Escape':<14} | {'F1':<9} | {'Coverage':<10}")
    print("-" * 86)
    for _, row in summary.iterrows():
        print(
            f"Lvl {int(row['shift_level']):<3} | {row['setting']:<7} | "
            f"{row['review_rate']*100:>10.2f}% | {row['defect_escape_rate']*100:>12.2f}% | "
            f"{row['f1']*100:>7.2f}% | {row['coverage']*100:>8.2f}%"
        )
    print("=" * 86)
    max_escape_on = float(df[df["setting"] == "ON"]["defect_escape_rate"].max())
    print(f"Max Defect Escape Rate (Correction ON): {max_escape_on * 100:.2f}%")
    print(f"Saved CSV   : {args.output_csv}")
    print(f"Saved Chart : {args.output_chart}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
