"""Master experiment runner and visual analysis generator for OmniInspect-AI (Prompt 8).

Loops over categories, seeds, and the full shift grid (resumable per combo).
Saves per-(category, seed) and aggregated CSVs, then generates figures & tables.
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

    print("\n[SUCCESS] Experiment runner complete. All figures and tables verified.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
