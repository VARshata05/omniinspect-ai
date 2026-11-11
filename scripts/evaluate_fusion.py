"""Evaluate fusion baselines and learned fusion methods (Prompt 6).

Trains all 8 fusion methods strictly on validation rows, calibrates operating points
on clean validation rows, and evaluates on held-out test rows across all illumination
shifts and levels.

Output
------
  results/fusion_eval.json – Full benchmark results with operating points and metrics.

Usage
-----
  python scripts/evaluate_fusion.py [--category bottle] [--input results/feature_table.parquet]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pyarrow.parquet as pq
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.fusion import evaluate_fusion_suite


def _format_table(header: list[str], rows: list[list[str]]) -> str:
    """Format tabular data into an aligned ASCII table."""
    col_widths = [len(h) for h in header]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    lines = [sep]

    header_line = "| " + " | ".join(f"{h:<{col_widths[i]}}" for i, h in enumerate(header)) + " |"
    lines.append(header_line)
    lines.append(sep)

    for row in rows:
        row_line = "| " + " | ".join(f"{str(val):<{col_widths[i]}}" for i, val in enumerate(row)) + " |"
        lines.append(row_line)

    lines.append(sep)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OmniInspect-AI fusion methods.")
    parser.add_argument("--category", default="bottle", help="Category to evaluate (default: bottle).")
    parser.add_argument(
        "--input", default="results/feature_table.parquet", help="Path to feature table parquet."
    )
    parser.add_argument(
        "--output", default="results/fusion_eval.json", help="Path to save evaluation JSON."
    )
    args = parser.parse_args()

    input_path = _REPO_ROOT / args.input
    if not input_path.exists():
        print(f"Error: {input_path} not found. Run scripts/build_feature_table.py first.")
        sys.exit(1)

    with open(_REPO_ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["system"]["seed"])
    df = pq.read_table(str(input_path)).to_pandas()

    print("\n" + "=" * 80)
    print(f"OmniInspect-AI: Multimodal Fusion Benchmark ({args.category.upper()})")
    print("=" * 80)

    results = evaluate_fusion_suite(df, seed=seed, category=args.category)

    # 1. Print Clean Operating Points & Performance Table
    print("\n[1] Clean Operating Points & Baseline Performance (Clean Test Partition):")
    clean_header = ["Fusion Method", "Calibrated Tau", "AUROC", "F1 Score", "Precision", "Recall"]
    clean_rows = []

    for method_name, m_res in results["clean_results"].items():
        tau = results["operating_points"][method_name]
        clean_rows.append([
            method_name,
            f"{tau:.4f}",
            f"{m_res['auroc'] * 100:.2f}%",
            f"{m_res['f1'] * 100:.2f}%",
            f"{m_res['precision'] * 100:.2f}%",
            f"{m_res['recall'] * 100:.2f}%",
        ])

    print(_format_table(clean_header, clean_rows))

    # 2. Print Level 4 Severe Shift Comparative Table
    print("\n[2] Robustness Under Maximum Distortion (Shift Level 4 - Clean Calibrated Operating Point):")
    shift_header = ["Shift Type (Lvl 4)", "YOLO-Only F1", "PatchCore F1", "OR-Rule F1", "LR-Branch F1", "LR-Branch+Cond F1"]
    shift_rows = []

    for shift_name in sorted(results["shift_results"]["yolo_only"].keys()):
        yolo_f1 = results["shift_results"]["yolo_only"][shift_name].get(4, {}).get("f1", 0.0)
        pc_f1 = results["shift_results"]["patchcore_only"][shift_name].get(4, {}).get("f1", 0.0)
        or_f1 = results["shift_results"]["or_rule"][shift_name].get(4, {}).get("f1", 0.0)
        lr_b_f1 = results["shift_results"]["logistic_regression_branch"][shift_name].get(4, {}).get("f1", 0.0)
        lr_bc_f1 = results["shift_results"]["logistic_regression_branch_condition"][shift_name].get(4, {}).get("f1", 0.0)

        shift_rows.append([
            shift_name,
            f"{yolo_f1 * 100:.1f}%",
            f"{pc_f1 * 100:.1f}%",
            f"{or_f1 * 100:.1f}%",
            f"{lr_b_f1 * 100:.1f}%",
            f"{lr_bc_f1 * 100:.1f}%",
        ])

    print(_format_table(shift_header, shift_rows))

    # Save results to JSON
    out_path = _REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Full evaluation results saved to: {out_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

