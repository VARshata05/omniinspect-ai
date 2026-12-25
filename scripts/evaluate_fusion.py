"""Evaluate fusion baselines and learned fusion methods (Prompt 6).

Trains all 8 fusion methods strictly on validation rows, calibrates operating points
on clean validation rows, and evaluates on held-out test rows across all illumination
shifts and levels, per (category, seed).

Output
------
  results/fusion_eval_{category}_seed{seed}.json  (per combo)
  results/fusion_eval.json                        (aggregated summary)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.fusion import evaluate_fusion_suite
from src.utils.artifacts import feature_table_path, get_category_seed_tag, load_split_with_hash


def _format_table(header: List[str], rows: List[List[str]]) -> str:
    """Format tabular data into an aligned ASCII table."""
    col_widths = [len(h) for h in header]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    lines = [sep]
    lines.append("| " + " | ".join(f"{h:<{col_widths[i]}}" for i, h in enumerate(header)) + " |")
    lines.append(sep)
    for row in rows:
        lines.append("| " + " | ".join(f"{str(val):<{col_widths[i]}}" for i, val in enumerate(row)) + " |")
    lines.append(sep)
    return "\n".join(lines)


def evaluate_combo(
    category: str,
    seed: int,
    res_dir: Path,
    splits_dir: Path,
    fallback_parquet: Path,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    tag = get_category_seed_tag(category, seed)
    per_out = res_dir / f"fusion_eval_{tag}.json"
    _, split_hash = load_split_with_hash(category, seed, splits_dir=splits_dir, verify_hash=True)

    per_parquet = feature_table_path(category, seed, results_dir=res_dir)
    input_path = per_parquet if per_parquet.exists() else fallback_parquet
    if not input_path.exists():
        raise FileNotFoundError(f"Feature table not found at {per_parquet} or {fallback_parquet}")

    if skip_existing and per_out.exists():
        with open(per_out, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("split_hash") == split_hash:
            print(f"[evaluate_fusion] Resumed cached result for {tag} (split={split_hash[:8]}).")
            return cached

    df = pq.read_table(str(input_path)).to_pandas()
    if "seed" in df.columns:
        df = df[(df["category"] == category) & (df["seed"].astype(int) == int(seed))].copy()
    else:
        df = df[df["category"] == category].copy()

    print("\n" + "=" * 80)
    print(f"OmniInspect-AI: Multimodal Fusion Benchmark ({category.upper()} | seed={seed})")
    print("=" * 80)

    results = evaluate_fusion_suite(df, seed=seed, category=category)
    results["category"] = category
    results["seed"] = int(seed)
    results["split_hash"] = split_hash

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

    per_out.parent.mkdir(parents=True, exist_ok=True)
    with open(per_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Saved {tag} fusion results to: {per_out}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OmniInspect-AI fusion methods.")
    parser.add_argument("--categories", nargs="+", default=None, help="Categories to evaluate.")
    parser.add_argument("--category", default=None, help="Single category alias.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds to evaluate.")
    parser.add_argument("--input", default="results/feature_table.parquet", help="Fallback combined parquet path.")
    parser.add_argument("--output-dir", default="results", help="Output directory.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip existing eval JSONs matching split hash.")
    args = parser.parse_args()

    with open(_REPO_ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.categories:
        categories = args.categories
    elif args.category:
        categories = [args.category]
    else:
        categories = cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])

    seeds = args.seeds or cfg.get("system", {}).get("seeds", [cfg["system"]["seed"]])
    res_dir = _REPO_ROOT / args.output_dir
    splits_dir = _REPO_ROOT / cfg.get("paths", {}).get("splits_dir", "splits")
    fallback_parquet = _REPO_ROOT / args.input

    all_results: Dict[str, Any] = {}
    for cat in categories:
        for seed in seeds:
            tag = get_category_seed_tag(cat, seed)
            all_results[tag] = evaluate_combo(
                cat, seed, res_dir, splits_dir, fallback_parquet, skip_existing=args.skip_existing
            )

    agg_out = res_dir / "fusion_eval.json"
    with open(agg_out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Aggregated fusion results saved to: {agg_out}\n")


if __name__ == "__main__":
    main()
