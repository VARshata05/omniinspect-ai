"""Figure and table generation for OmniInspect-AI benchmark (Prompt 8).

Reproducibility Guarantee:
- Every figure and table is generated strictly from results/*.csv files alone.
- Re-running this module regenerates all artifacts deterministically.

Generated Artifacts:
- results/figures/auroc_vs_severity.png           : AUROC vs shift severity per method (with 95% CI)
- results/figures/fpr_vs_severity.png             : FPR at clean threshold vs severity (with 95% CI)
- results/figures/risk_coverage_curves.png        : Empirical Risk-Coverage curves
- results/figures/ablation_condition_features.png : Grouped bar chart (with vs without condition features)
- results/tables/benchmark_summary.md             : Markdown summary table with 95% CIs
- results/tables/benchmark_summary.tex            : LaTeX summary table for publication
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Method color and label mapping for publication-quality figures
METHOD_STYLES = {
    "yolo_only": {"label": "YOLO-Only", "color": "#1f77b4", "linestyle": "--"},
    "patchcore_only": {"label": "PatchCore-Only", "color": "#2ca02c", "linestyle": "-."},
    "or_rule": {"label": "OR-Rule Fusion", "color": "#ff7f0e", "linestyle": ":"},
    "max_zscore": {"label": "Max Z-Score", "color": "#9467bd", "linestyle": "-"},
    "average_zscore": {"label": "Avg Z-Score", "color": "#8c564b", "linestyle": "-"},
    "logistic_regression_branch": {"label": "LR (Branch Only)", "color": "#e377c2", "linestyle": "--"},
    "logistic_regression_branch_condition": {"label": "LR (Branch + Cond)", "color": "#d62728", "linestyle": "-"},
    "hist_gradient_boosting": {"label": "HistGBDT (Branch + Cond)", "color": "#17becf", "linestyle": "-"},
}


def plot_auroc_vs_severity(df_metrics: pd.DataFrame, output_path: Path) -> Path:
    """Plot (a): AUROC vs shift severity per method across all shift types."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shifts = sorted(df_metrics["shift_name"].unique())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
    axes = axes.flatten()

    for idx, s_name in enumerate(shifts):
        ax = axes[idx]
        sub = df_metrics[df_metrics["shift_name"] == s_name]

        for m_name in [
            "yolo_only",
            "patchcore_only",
            "or_rule",
            "logistic_regression_branch",
            "logistic_regression_branch_condition",
        ]:
            m_sub = (
                sub[sub["method"] == m_name]
                .groupby("shift_level", as_index=False)[["auroc_mean", "auroc_ci_low", "auroc_ci_high"]]
                .mean()
                .sort_values("shift_level")
            )
            if len(m_sub) == 0:
                continue

            style = METHOD_STYLES.get(m_name, {"label": m_name, "color": "gray", "linestyle": "-"})
            x = m_sub["shift_level"].values
            y = m_sub["auroc_mean"].values
            y_low = m_sub["auroc_ci_low"].values
            y_high = m_sub["auroc_ci_high"].values

            ax.plot(x, y, label=style["label"], color=style["color"], linestyle=style["linestyle"], linewidth=2)
            ax.fill_between(x, y_low, y_high, color=style["color"], alpha=0.15)

        ax.set_title(f"Shift: {s_name.replace('_', ' ').title()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Severity Level (0=Clean, 4=Max)", fontsize=10)
        ax.set_ylabel("AUROC", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)

    # Hide unused subplots if fewer than 6 shifts
    for j in range(len(shifts), len(axes)):
        fig.delaxes(axes[j])

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=11)
    plt.suptitle("OmniInspect-AI: AUROC vs Illumination Shift Severity (with 95% Bootstrap CIs)", fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def plot_fpr_vs_severity(df_metrics: pd.DataFrame, output_path: Path) -> Path:
    """Plot (b): False-positive rate at clean-calibrated threshold vs severity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shifts = sorted(df_metrics["shift_name"].unique())

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
    axes = axes.flatten()

    for idx, s_name in enumerate(shifts):
        ax = axes[idx]
        sub = df_metrics[df_metrics["shift_name"] == s_name]

        for m_name in [
            "yolo_only",
            "patchcore_only",
            "or_rule",
            "logistic_regression_branch",
            "logistic_regression_branch_condition",
        ]:
            m_sub = (
                sub[sub["method"] == m_name]
                .groupby("shift_level", as_index=False)[["fpr_mean", "fpr_ci_low", "fpr_ci_high"]]
                .mean()
                .sort_values("shift_level")
            )
            if len(m_sub) == 0:
                continue

            style = METHOD_STYLES.get(m_name, {"label": m_name, "color": "gray", "linestyle": "-"})
            x = m_sub["shift_level"].values
            y = m_sub["fpr_mean"].values
            y_low = m_sub["fpr_ci_low"].values
            y_high = m_sub["fpr_ci_high"].values

            ax.plot(x, y, label=style["label"], color=style["color"], linestyle=style["linestyle"], linewidth=2)
            ax.fill_between(x, y_low, y_high, color=style["color"], alpha=0.15)

        ax.set_title(f"Shift: {s_name.replace('_', ' ').title()}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Severity Level (0=Clean, 4=Max)", fontsize=10)
        ax.set_ylabel("False Positive Rate (FPR)", fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)

    for j in range(len(shifts), len(axes)):
        fig.delaxes(axes[j])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=11)
    plt.suptitle("OmniInspect-AI: False Positive Rate at Clean Threshold vs Severity (with 95% CIs)", fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def plot_risk_coverage_curves(df_rc: pd.DataFrame, output_path: Path) -> Path:
    """Plot (c): Selective Classification Risk-Coverage Curves (Geifman & El-Yaniv)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Clean condition (level 0)
    clean_rc = df_rc[df_rc["shift_level"] == 0]
    for m_name in [
        "yolo_only",
        "patchcore_only",
        "or_rule",
        "logistic_regression_branch",
        "logistic_regression_branch_condition",
        "hist_gradient_boosting",
    ]:
        m_sub = clean_rc[clean_rc["method"] == m_name].groupby("coverage")["risk"].mean().reset_index()
        if len(m_sub) == 0:
            continue
        style = METHOD_STYLES.get(m_name, {"label": m_name, "color": "gray", "linestyle": "-"})
        ax1.plot(m_sub["coverage"], m_sub["risk"], label=style["label"], color=style["color"], linewidth=2)

    ax1.set_title("Clean Test Partition (Level 0)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Coverage C (Fraction Automated)", fontsize=11)
    ax1.set_ylabel("Selective Risk (Covered Error Rate)", fontsize=11)
    ax1.set_xlim(0.0, 1.05)
    ax1.set_ylim(-0.02, 0.40)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=9, loc="upper left")

    # Right: Severe shift (level 4 aggregated)
    severe_rc = df_rc[df_rc["shift_level"] == 4]
    for m_name in [
        "yolo_only",
        "patchcore_only",
        "or_rule",
        "logistic_regression_branch",
        "logistic_regression_branch_condition",
        "hist_gradient_boosting",
    ]:
        m_sub = severe_rc[severe_rc["method"] == m_name].groupby("coverage")["risk"].mean().reset_index()
        if len(m_sub) == 0:
            continue
        style = METHOD_STYLES.get(m_name, {"label": m_name, "color": "gray", "linestyle": "-"})
        ax2.plot(m_sub["coverage"], m_sub["risk"], label=style["label"], color=style["color"], linewidth=2)

    ax2.set_title("Severe Shift (Level 4 Mean)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Coverage C (Fraction Automated)", fontsize=11)
    ax2.set_ylabel("Selective Risk (Covered Error Rate)", fontsize=11)
    ax2.set_xlim(0.0, 1.05)
    ax2.set_ylim(-0.02, 0.60)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=9, loc="upper left")

    plt.suptitle("OmniInspect-AI: Empirical Risk-Coverage Tradeoff", fontsize=14)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def plot_ablation_bar_chart(df_ablation: pd.DataFrame, output_path: Path) -> Path:
    """Plot (d): Ablation bar chart comparing branch-only vs branch+condition vs tree models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Evaluate mean F1 across clean (0) and severe shift (4)
    sub = df_ablation[df_ablation["shift_level"].isin([0, 4])]

    scenarios = ["Clean (Lvl 0)", "Severe Shift (Lvl 4)"]
    variants = [
        ("logistic_regression_branch", "Branch Only (LR)", "#e377c2"),
        ("logistic_regression_branch_condition", "Branch + Condition (LR)", "#d62728"),
        ("hist_gradient_boosting", "Branch + Condition (HistGBDT)", "#17becf"),
    ]

    x = np.arange(len(scenarios))
    bar_width = 0.25

    for i, (var_key, var_label, color) in enumerate(variants):
        f1_vals = []
        for lvl in [0, 4]:
            val = sub[(sub["variant"] == var_key) & (sub["shift_level"] == lvl)]["f1"].mean()
            f1_vals.append(val if not np.isnan(val) else 0.0)

        offset = (i - 1) * bar_width
        rects = ax.bar(x + offset, f1_vals, bar_width, label=var_label, color=color, alpha=0.85, edgecolor="black")
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height*100:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("OmniInspect-AI Ablation: Impact of Condition Features on Inspection Robustness", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=10, loc="upper right")

    plt.tight_layout()
    plt.savefig(str(output_path), dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def generate_results_tables(
    df_metrics: pd.DataFrame,
    md_output_path: Path,
    tex_output_path: Path,
) -> Tuple[Path, Path]:
    """Generate (e): Markdown and LaTeX publication tables summarizing clean and shift results."""
    md_output_path.parent.mkdir(parents=True, exist_ok=True)
    tex_output_path.parent.mkdir(parents=True, exist_ok=True)

    methods = [
        "yolo_only",
        "patchcore_only",
        "or_rule",
        "max_zscore",
        "average_zscore",
        "logistic_regression_branch",
        "logistic_regression_branch_condition",
        "hist_gradient_boosting",
    ]

    # Clean (level 0) and Severe (level 4) aggregations
    clean_sub = df_metrics[df_metrics["shift_level"] == 0]
    severe_sub = df_metrics[df_metrics["shift_level"] == 4]

    rows = []
    for m in methods:
        style = METHOD_STYLES.get(m, {"label": m})
        m_label = style["label"]

        # Clean
        c_m = clean_sub[clean_sub["method"] == m]
        c_auroc = c_m["auroc_mean"].mean()
        c_auroc_lo = c_m["auroc_ci_low"].mean()
        c_auroc_hi = c_m["auroc_ci_high"].mean()
        c_f1 = c_m["f1_mean"].mean()
        c_fpr = c_m["fpr_mean"].mean()

        # Severe
        s_m = severe_sub[severe_sub["method"] == m]
        s_auroc = s_m["auroc_mean"].mean()
        s_auroc_lo = s_m["auroc_ci_low"].mean()
        s_auroc_hi = s_m["auroc_ci_high"].mean()
        s_f1 = s_m["f1_mean"].mean()
        s_fpr = s_m["fpr_mean"].mean()

        rows.append({
            "Method": m_label,
            "Clean AUROC (95% CI)": f"{c_auroc*100:.1f} [{c_auroc_lo*100:.1f}, {c_auroc_hi*100:.1f}]",
            "Clean F1": f"{c_f1*100:.1f}%",
            "Clean FPR": f"{c_fpr*100:.1f}%",
            "Severe Shift AUROC (95% CI)": f"{s_auroc*100:.1f} [{s_auroc_lo*100:.1f}, {s_auroc_hi*100:.1f}]",
            "Severe F1": f"{s_f1*100:.1f}%",
            "Severe FPR": f"{s_fpr*100:.1f}%",
        })

    summary_df = pd.DataFrame(rows)

    # 1. Markdown Table (native formatting without tabulate dependency)
    headers = list(summary_df.columns)
    md_lines = ["| " + " | ".join(headers) + " |"]
    md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in summary_df.iterrows():
        md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    md_text = "\n".join(md_lines)

    with open(md_output_path, "w", encoding="utf-8") as f:
        f.write("# OmniInspect-AI: Multi-Branch & Condition-Aware Fusion Benchmark Summary\n\n")
        f.write(md_text + "\n")

    # 2. LaTeX Table
    tex_text = summary_df.to_latex(
        index=False,
        caption="OmniInspect-AI Multimodal Fusion Benchmark with 95\\% Bootstrap Confidence Intervals.",
        label="tab:omniinspect_results",
        column_format="lcccccc",
    )
    with open(tex_output_path, "w", encoding="utf-8") as f:
        f.write(tex_text)

    return md_output_path, tex_output_path


def generate_all_figures_and_tables(results_dir: Path) -> Dict[str, Path]:
    """Regenerate all 4 figures and 2 tables strictly from CSV files alone."""
    metrics_csv = results_dir / "benchmark_metrics.csv"
    rc_csv = results_dir / "risk_coverage.csv"
    ablation_csv = results_dir / "ablation.csv"

    if not metrics_csv.exists() or not rc_csv.exists() or not ablation_csv.exists():
        raise FileNotFoundError(
            f"Missing required CSVs in {results_dir}. "
            f"Expected benchmark_metrics.csv, risk_coverage.csv, and ablation.csv."
        )

    df_metrics = pd.read_csv(metrics_csv)
    df_rc = pd.read_csv(rc_csv)
    df_ablation = pd.read_csv(ablation_csv)

    fig_dir = results_dir / "figures"
    table_dir = results_dir / "tables"

    p_auroc = plot_auroc_vs_severity(df_metrics, fig_dir / "auroc_vs_severity.png")
    p_fpr = plot_fpr_vs_severity(df_metrics, fig_dir / "fpr_vs_severity.png")
    p_rc = plot_risk_coverage_curves(df_rc, fig_dir / "risk_coverage_curves.png")
    p_ablation = plot_ablation_bar_chart(df_ablation, fig_dir / "ablation_condition_features.png")
    p_md, p_tex = generate_results_tables(
        df_metrics,
        table_dir / "benchmark_summary.md",
        table_dir / "benchmark_summary.tex",
    )

    return {
        "auroc_vs_severity": p_auroc,
        "fpr_vs_severity": p_fpr,
        "risk_coverage_curves": p_rc,
        "ablation_condition_features": p_ablation,
        "summary_markdown": p_md,
        "summary_latex": p_tex,
    }

