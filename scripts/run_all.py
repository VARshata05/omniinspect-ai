"""Master experiment runner and visual analysis generator for OmniInspect-AI (Prompt 8).

Loops over categories, seeds, and the full shift grid.
Saves all benchmark metrics with bootstrap 95% confidence intervals to CSV files:
  - results/benchmark_metrics.csv
  - results/risk_coverage.csv
  - results/ablation.csv

Generates publication-quality figures and tables strictly from the CSVs:
  - (a) results/figures/auroc_vs_severity.png
  - (b) results/figures/fpr_vs_severity.png
  - (c) results/figures/risk_coverage_curves.png
  - (d) results/figures/ablation_condition_features.png
  - (e) results/tables/benchmark_summary.md & .tex

Usage
-----
  # Full benchmark run:
  python scripts/run_all.py --categories bottle --seeds 42 --n_bootstraps 500

  # Regenerate figures strictly from CSVs alone:
  python scripts/run_all.py --figures_only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from scripts.eval_correction import evaluate_condition_correction
from scripts.simulate_feedback import simulate_feedback
from scripts.train_feedback_model import train_and_save_feedback_model
from src.eval import generate_all_figures_and_tables, run_experiment_suite


def main() -> None:
    with open(_REPO_ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    default_cats = cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])
    default_seeds = cfg.get("system", {}).get("seeds", [42, 123, 456])

    parser = argparse.ArgumentParser(description="OmniInspect-AI Master Experiment Runner.")
    parser.add_argument(
        "--categories", nargs="+", default=default_cats, help="Categories to benchmark."
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=default_seeds, help="Random seeds."
    )
    parser.add_argument(
        "--feature_table",
        default="results/feature_table.parquet",
        help="Fallback combined feature table parquet file.",
    )
    parser.add_argument(
        "--output_dir", default="results", help="Directory where CSVs, figures, and tables are saved."
    )
    parser.add_argument(
        "--n_bootstraps",
        type=int,
        default=500,
        help="Number of bootstrap resamples for 95%% confidence intervals (default: 500).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip completed (category, seed) CSVs on resume.",
    )
    parser.add_argument(
        "--figures_only",
        action="store_true",
        help="Skip model evaluation; regenerate all figures and tables strictly from existing CSVs.",
    )
    parser.add_argument(
        "--phase2",
        action="store_true",
        help="Also run Phase 2 evaluations (Feature 2 condition correction + Feature 1 feedback CV).",
    )
    args = parser.parse_args()

    output_dir = _REPO_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    ft_path = _REPO_ROOT / args.feature_table

    print("\n" + "=" * 80)
    print("OmniInspect-AI: Master Experiment Runner (Base-v1)")
    print("=" * 80)

    if not args.figures_only:
        print(f"Categories   : {args.categories}")
        print(f"Seeds        : {args.seeds}")
        print(f"Bootstraps   : {args.n_bootstraps} iterations (95% CI)")
        print(f"Output Dir   : {output_dir}")

        run_experiment_suite(
            feature_table_path_arg=ft_path if ft_path.exists() else None,
            output_dir=output_dir,
            categories=args.categories,
            seeds=args.seeds,
            n_bootstraps=args.n_bootstraps,
            skip_existing=args.skip_existing,
        )

    print("\n--- Generating Publication Figures & Tables from CSVs Alone ---")
    generated = generate_all_figures_and_tables(output_dir)

    print("\nGenerated Artifacts:")
    for name, path in generated.items():
        size_kb = path.stat().st_size / 1024
        print(f"  [{name:<28}] -> {path.relative_to(_REPO_ROOT)} ({size_kb:.1f} KB)")

    if args.phase2:
        print("\n--- Running Phase 2 Evaluations (Feature 2 & Feature 1) ---")
        phase2_seed = int(args.seeds[0]) if args.seeds else 42
        for cat in args.categories:
            corr_df = evaluate_condition_correction(category=cat, seed=phase2_seed)
            print(
                f"  [Feature 2: {cat}] Correction eval saved -> results/correction_eval.csv "
                f"({len(corr_df)} rows), results/figures/correction_before_after.png"
            )
            sim_summary = simulate_feedback(category=cat, seed=phase2_seed, overwrite=True)
            fb_report = train_and_save_feedback_model(category=cat, seed=phase2_seed)
            auc_val = fb_report.get("cv_auc_roc")
            auc_str = f"{auc_val:.4f}" if auc_val is not None else "N/A"
            print(
                f"  [Feature 1: {cat}] Simulated {sim_summary['num_records_written']} samples -> "
                f"CV AUC-ROC={auc_str}, saved results/feedback_eval.json"
            )

    print("\n[SUCCESS] Experiment runner complete. All figures and tables verified.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
