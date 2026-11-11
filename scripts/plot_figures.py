"""Regenerate all OmniInspect-AI benchmark figures and tables from CSVs alone.

Reproducibility Guarantee:
- Reads strictly from results/benchmark_metrics.csv, results/risk_coverage.csv, and results/ablation.csv.
- Regenerates:
  - results/figures/auroc_vs_severity.png
  - results/figures/fpr_vs_severity.png
  - results/figures/risk_coverage_curves.png
  - results/figures/ablation_condition_features.png
  - results/tables/benchmark_summary.md
  - results/tables/benchmark_summary.tex

Usage
-----
  python scripts/plot_figures.py [--results_dir results]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.eval import generate_all_figures_and_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate figures from CSVs alone.")
    parser.add_argument("--results_dir", default="results", help="Directory containing CSV results.")
    args = parser.parse_args()

    results_dir = _REPO_ROOT / args.results_dir
    print(f"\nRegenerating all figures and tables from CSVs in: {results_dir}...")

    artifacts = generate_all_figures_and_tables(results_dir)
    print("\nRegenerated Artifacts:")
    for name, path in artifacts.items():
        print(f"  {name:<30}: {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    print("\n[OK] All figures successfully regenerated from CSVs alone.\n")


if __name__ == "__main__":
    main()

