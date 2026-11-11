"""Evaluate 3-way triage and risk-coverage curves (Prompt 7).

Evaluates all 8 fusion methods under industrial 3-way triage:
- From validation data: picks t_low (defect rate in accepted <= 2%) and t_high (precision in rejected >= 90%).
- Condition rule: forces REVIEW when embedding distance condition score exceeds validation cutoff.
- Computes review rate, missed defects among accepted, false rejects among rejected,
  recall on UNKNOWN defect types, and risk-coverage curves.
- Verifies Acceptance Criterion: with review rate set to 0, decisions match Prompt 6 decisions.

Output
------
  results/triage_eval.json – Full triage and risk-coverage benchmark results.

Usage
-----
  python scripts/evaluate_triage.py [--category bottle] [--input results/feature_table.parquet]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.fusion import get_all_fusion_methods
from src.triage import (
    TriagePolicy,
    compute_risk_coverage_curve,
    compute_triage_metrics,
)


def _format_table(header: List[str], rows: List[List[str]]) -> str:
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
    parser = argparse.ArgumentParser(description="Evaluate OmniInspect-AI triage and risk-coverage.")
    parser.add_argument("--category", default="bottle", help="Category to evaluate (default: bottle).")
    parser.add_argument(
        "--input", default="results/feature_table.parquet", help="Path to feature table parquet."
    )
    parser.add_argument(
        "--output", default="results/triage_eval.json", help="Path to save evaluation JSON."
    )
    args = parser.parse_args()

    input_path = _REPO_ROOT / args.input
    if not input_path.exists():
        print(f"Error: {input_path} not found. Run scripts/build_feature_table.py first.")
        sys.exit(1)

    with open(_REPO_ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["system"]["seed"])
    triage_cfg = cfg.get("triage", {})
    max_acc_def = float(triage_cfg.get("max_accepted_defect_rate", 0.02))
    min_rej_prec = float(triage_cfg.get("min_rejected_precision", 0.90))
    emb_pct = float(triage_cfg.get("embedding_cutoff_percentile", 95.0))

    df = pq.read_table(str(input_path)).to_pandas()
    if args.category is not None:
        df = df[df["category"] == args.category].copy()

    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    val_clean = val_df[val_df["shift_level"] == 0].copy()
    test_clean = test_df[test_df["shift_level"] == 0].copy()

    methods = get_all_fusion_methods(seed=seed)
    policies: Dict[str, TriagePolicy] = {}

    print("\n" + "=" * 90)
    print(f"OmniInspect-AI: 3-Way Triage & Risk-Coverage Benchmark ({args.category.upper()})")
    print(f"Constraints: Max Accepted Defect Rate <= {max_acc_def*100:.1f}%, Min Rejected Precision >= {min_rej_prec*100:.1f}%")
    print("=" * 90)

    # 1. Fit models, calibrate thresholds & triage policies on validation data
    for name, method in methods.items():
        method.fit(val_df)
        tau = method.calibrate_operating_point(val_clean)
        val_scores = method.predict_score(val_df)

        policy = TriagePolicy(
            max_accepted_defect_rate=max_acc_def,
            min_rejected_precision=min_rej_prec,
            embedding_cutoff_percentile=emb_pct,
            operating_threshold=tau,
        )
        policy.calibrate(val_df, val_scores, operating_threshold=tau)
        policies[name] = policy

    # 2. Acceptance Verification Check (Review Rate = 0 matches Prompt 6)
    print("\n[Acceptance Verification: Review Rate = 0 vs Prompt 6 Decisions]")
    all_matched = True
    for name, method in methods.items():
        prompt6_preds = method.predict_binary(test_df)
        test_scores = method.predict_score(test_df)
        triage_decisions_zero_rev = policies[name].predict(test_scores, enable_review=False)
        triage_binary = np.where(triage_decisions_zero_rev == "REJECT", 1, 0)
        match = bool(np.array_equal(prompt6_preds, triage_binary))
        if not match:
            all_matched = False
        print(f"  {name:<38}: Match Prompt 6? {'✓ YES' if match else '✗ MISMATCH'}")

    assert all_matched, "Acceptance criterion failed: Triage with review_rate=0 must match Prompt 6 decisions!"
    print("  -> ACCEPTANCE CRITERION VERIFIED: Triage matches Prompt 6 decisions with 0 deviation.")

    # 3. Clean Test Partition Triage Evaluation Table
    print("\n[1] Clean Test Inspection Triage Performance:")
    clean_header = [
        "Fusion Method",
        "t_low",
        "t_high",
        "Rev Rate",
        "Missed Defect Rate",
        "False Rej Rate",
        "Unknown Caught",
        "AURC",
    ]
    clean_rows = []

    clean_results: Dict[str, Any] = {}
    y_test_clean = (test_clean["label"] == "defective").astype(int).values
    novelty_clean = test_clean["novelty"].values
    dists_clean = test_clean["pc_knn_dist_to_normal"].values

    for name, method in methods.items():
        policy = policies[name]
        scores = method.predict_score(test_clean)
        decisions = policy.predict(scores, dists_clean, enable_review=True)

        metrics = compute_triage_metrics(y_test_clean, decisions, novelty_clean)
        rc_curve = compute_risk_coverage_curve(scores, y_test_clean, policy.operating_threshold)
        metrics["aurc"] = rc_curve["aurc"]
        metrics["risk_coverage_curve"] = rc_curve
        clean_results[name] = metrics

        clean_rows.append([
            name,
            f"{policy.t_low:.4f}",
            f"{policy.t_high:.4f}",
            f"{metrics['review_rate'] * 100:.1f}%",
            f"{metrics['missed_defects_rate'] * 100:.1f}% ({metrics['missed_defects_count']}/{metrics['num_accepted']})",
            f"{metrics['false_rejects_rate'] * 100:.1f}% ({metrics['false_rejects_count']}/{metrics['num_rejected']})",
            f"{metrics['unknown_defect_recall_caught'] * 100:.1f}%",
            f"{rc_curve['aurc']:.4f}",
        ])

    print(_format_table(clean_header, clean_rows))

    # 4. Severe Shift Evaluation Table (Shift Level 4)
    print("\n[2] Maximum Distortion Safety (Shift Level 4 - Human Review Safeguard):")
    shift_header = [
        "Shift Scenario (Lvl 4)",
        "YOLO RevRate",
        "YOLO UnknownCaught",
        "LR-Cond RevRate",
        "LR-Cond UnknownCaught",
    ]
    shift_rows = []
    shift_results: Dict[str, Dict[str, Dict[int, Any]]] = {m: {} for m in methods}

    unique_shifts = sorted(test_df["shift_name"].unique())
    unique_levels = sorted(test_df["shift_level"].unique())

    for shift_name in unique_shifts:
        for m in methods:
            shift_results[m][shift_name] = {}

        for level in unique_levels:
            lvl_key = int(level)
            subset = test_df[(test_df["shift_name"] == shift_name) & (test_df["shift_level"] == level)]
            if len(subset) == 0:
                continue

            y_sub = (subset["label"] == "defective").astype(int).values
            nov_sub = subset["novelty"].values
            dists_sub = subset["pc_knn_dist_to_normal"].values

            for m_name, method in methods.items():
                policy = policies[m_name]
                scores = method.predict_score(subset)
                decisions = policy.predict(scores, dists_sub, enable_review=True)
                m_metrics = compute_triage_metrics(y_sub, decisions, nov_sub)
                shift_results[m_name][shift_name][lvl_key] = m_metrics

        # Extract level 4 metrics for the summary table
        yolo_lvl4 = shift_results["yolo_only"][shift_name].get(4, {})
        lr_lvl4 = shift_results["logistic_regression_branch_condition"][shift_name].get(4, {})
        shift_rows.append([
            shift_name,
            f"{yolo_lvl4.get('review_rate', 0.0) * 100:.1f}%",
            f"{yolo_lvl4.get('unknown_defect_recall_caught', 0.0) * 100:.1f}%",
            f"{lr_lvl4.get('review_rate', 0.0) * 100:.1f}%",
            f"{lr_lvl4.get('unknown_defect_recall_caught', 0.0) * 100:.1f}%",
        ])

    print(_format_table(shift_header, shift_rows))

    # Save complete evaluation output to JSON
    out_dict = {
        "category": args.category,
        "config_constraints": {
            "max_accepted_defect_rate": max_acc_def,
            "min_rejected_precision": min_rej_prec,
            "embedding_cutoff_percentile": emb_pct,
        },
        "calibrated_policies": {
            m: {
                "t_low": policies[m].t_low,
                "t_high": policies[m].t_high,
                "operating_threshold": policies[m].operating_threshold,
                "embedding_cutoff": policies[m].embedding_cutoff,
            }
            for m in methods
        },
        "clean_results": clean_results,
        "shift_results": shift_results,
    }

    out_path = _REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_dict, f, indent=2)

    print(f"\n[OK] Full triage benchmark results saved to: {out_path}")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()

