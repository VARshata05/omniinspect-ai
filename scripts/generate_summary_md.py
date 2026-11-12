#!/usr/bin/env python3
"""CLI utility to auto-generate results/summary.md from empirical results CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.eval.summary import generate_summary_markdown


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-generate results/summary.md from results CSV files."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(_REPO_ROOT / "results"),
        help="Directory containing benchmark CSV files (default: results).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "results" / "summary.md"),
        help="Path for generated summary markdown file (default: results/summary.md).",
    )
    args = parser.parse_args()

    print(f"Generating summary report from CSVs in: {args.results_dir}...")
    out_path = generate_summary_markdown(results_dir=args.results_dir, output_path=args.output)
    print(f"Successfully generated: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

