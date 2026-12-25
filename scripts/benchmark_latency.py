#!/usr/bin/env python3
"""CPU Latency and Throughput Benchmarking CLI for OmniInspect-AI.

Measures median and 95th percentile CPU execution latencies across:
1. YOLO detection branch
2. PatchCore anomaly localization branch
3. Condition estimation & multimodal fusion layer
4. Total end-to-end inspection pipeline

Supports benchmarking individual or all (category, seed) combinations with resumability.
Saves per-combo files and aggregated results/latency_benchmark.csv & latency_summary.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.app.inspector import InspectionPipeline
from src.eval.latency import (
    benchmark_pipeline_latency,
    get_cpu_info,
    get_model_file_sizes,
    save_latency_results,
)
from src.utils.artifacts import get_category_seed_tag


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark CPU latency and memory footprint for OmniInspect-AI."
    )
    parser.add_argument("--categories", nargs="+", default=None, help="Categories to benchmark.")
    parser.add_argument("--category", type=str, default=None, help="Single category alias.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds to benchmark.")
    parser.add_argument("--runs", type=int, default=10, help="Number of timed repetitions per combo.")
    parser.add_argument("--warmup", type=int, default=3, help="Number of warmup iterations per combo.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip completed latency CSVs.")
    return parser.parse_args()


def benchmark_single(
    category: str,
    seed: int,
    runs: int,
    warmup: int,
    out_dir: Path,
    skip_existing: bool = False,
) -> pd.DataFrame:
    tag = get_category_seed_tag(category, seed)
    csv_p = out_dir / f"latency_benchmark_{tag}.csv"
    md_p = out_dir / "tables" / f"latency_summary_{tag}.md"

    if skip_existing and csv_p.exists() and md_p.exists():
        print(f"[benchmark_latency] Resumed cached latency CSV for {tag}.")
        df = pd.read_csv(csv_p)
        if "category" not in df.columns:
            df["category"] = category
            df["seed"] = int(seed)
        return df

    img_path = _REPO_ROOT / "data" / "mvtec" / category / "test" / "good" / "000.png"
    if not img_path.exists():
        img_rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
    else:
        bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    sizes = get_model_file_sizes(category=category, seed=seed)
    print(f"\n[benchmark_latency] {tag} | YOLO={sizes['yolo_mb']}MB | PatchCore={sizes['patchcore_mb']}MB")

    pipeline = InspectionPipeline(category=category, seed=seed)
    data = benchmark_pipeline_latency(pipeline=pipeline, image=img_rgb, num_warmup=warmup, num_runs=runs)
    save_latency_results(benchmark_data=data, output_csv=csv_p, output_md=md_p)

    tot = data["stages"]["total_pipeline"]
    print(f"  -> Median={tot['median_ms']:.2f} ms | P95={tot['p95_ms']:.2f} ms | FPS={tot['measured_fps']:.2f}")

    df = pd.read_csv(csv_p)
    df["category"] = category
    df["seed"] = int(seed)
    return df


def main() -> int:
    args = parse_args()
    with open(_REPO_ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.categories:
        categories = args.categories
    elif args.category:
        categories = [args.category]
    else:
        categories = cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])

    seeds = args.seeds or cfg.get("system", {}).get("seeds", [42, 123, 456])
    out_dir = _REPO_ROOT / cfg.get("paths", {}).get("results_dir", "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    sys_info = get_cpu_info()
    print("=" * 80)
    print("OmniInspect-AI: CPU Latency & Throughput Benchmark")
    print("=" * 80)
    print(f"CPU Model : {sys_info['cpu_model']} ({sys_info['logical_cores']} cores)")

    dfs: List[pd.DataFrame] = []
    for cat in categories:
        for seed in seeds:
            df_c = benchmark_single(
                category=cat,
                seed=seed,
                runs=args.runs,
                warmup=args.warmup,
                out_dir=out_dir,
                skip_existing=args.skip_existing,
            )
            dfs.append(df_c)

    if not dfs:
        return 1

    all_df = pd.concat(dfs, ignore_index=True)
    agg_df = (
        all_df.groupby("stage", sort=False, as_index=False)[
            ["median_latency_ms", "p95_latency_ms", "mean_latency_ms", "std_latency_ms", "measured_fps", "model_size_mb"]
        ]
        .mean()
    )
    agg_csv = out_dir / "latency_benchmark.csv"
    agg_df.to_csv(agg_csv, index=False, float_format="%.2f")

    # Save aggregated Markdown summary
    agg_md = out_dir / "tables" / "latency_summary.md"
    agg_md.parent.mkdir(parents=True, exist_ok=True)
    total_row = agg_df[agg_df["stage"] == "total_pipeline"].iloc[0]
    stage_labels = {
        "yolo_branch": "YOLO Detection Branch",
        "patchcore_branch": "PatchCore Anomaly Branch",
        "fusion_and_condition": "Condition & Fusion Layer",
        "total_pipeline": "**Total End-to-End Pipeline**",
    }
    md_lines = [
        "# OmniInspect-AI CPU Latency and Throughput Benchmark",
        "",
        "## System Hardware Specifications",
        f"- **CPU Model**: `{sys_info['cpu_model']}`",
        f"- **Logical Cores**: `{sys_info['logical_cores']}`",
        f"- **Platform / Architecture**: `{sys_info['platform']}` (`{sys_info['architecture']}`)",
        f"- **Python Version**: `{sys_info['python_version']}`",
        f"- **Evaluated Combos**: `{len(dfs)}` ({', '.join(categories)} × seeds {seeds}; timed repetitions per combo: {args.runs})",
        "",
        "## Mean CPU Latency Across Categories & Seeds",
        "",
        "| Pipeline Stage | Median Latency (ms) | 95th Pct Latency (ms) | Mean ± Std (ms) | Measured Throughput (FPS) | Mean Footprint (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in agg_df.iterrows():
        lbl = stage_labels.get(str(r["stage"]), str(r["stage"]))
        sz = f"{r['model_size_mb']:.2f} MB" if r["model_size_mb"] > 0 else "—"
        md_lines.append(
            f"| {lbl} | {r['median_latency_ms']:.2f} ms | {r['p95_latency_ms']:.2f} ms | "
            f"{r['mean_latency_ms']:.2f} ± {r['std_latency_ms']:.2f} ms | {r['measured_fps']:.2f} FPS | {sz} |"
        )
    is_rt = float(total_row["measured_fps"]) >= 30.0
    md_lines.extend([
        "",
        "## Honest Real-Time Performance Assessment",
        "> [!IMPORTANT]",
        f"> Measured mean across all {len(dfs)} models: {total_row['measured_fps']:.2f} FPS ({total_row['median_latency_ms']:.2f} ms median latency) on CPU.",
        "",
        f"- **Standard Real-Time Threshold (30 FPS)**: `{'SATISFIED' if is_rt else 'NOT CLAIMED (Honest Empirical Finding)'}`",
        f"- **Measured Throughput**: `{total_row['measured_fps']:.2f} FPS` on CPU without GPU acceleration.",
    ])
    agg_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved aggregated latency CSV: {agg_csv}")
    print(f"Saved aggregated latency MD : {agg_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
