#!/usr/bin/env python3
"""CPU Latency and Throughput Benchmarking CLI for OmniInspect-AI.

Measures median and 95th percentile CPU execution latencies across:
1. YOLO detection branch
2. PatchCore anomaly localization branch
3. Condition estimation & multimodal fusion layer
4. Total end-to-end inspection pipeline

Supports benchmarking individual or all (category, seed) combinations with resumability,
plus optional Feature 2 condition-correction overhead comparison (`--compare-correction`).
Saves per-combo files and aggregated results/latency_benchmark.csv & latency_summary.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.app.inspector import InspectionPipeline
from src.eval.latency import (
    benchmark_correction_comparison,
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
    parser.add_argument(
        "--compare-correction",
        action="store_true",
        help="Also benchmark and report end-to-end latency with condition correction OFF vs ON.",
    )
    return parser.parse_args()


def _load_benchmark_image(category: str) -> np.ndarray:
    img_path = _REPO_ROOT / "data" / "mvtec" / category / "test" / "good" / "000.png"
    if not img_path.exists():
        return np.full((224, 224, 3), 128, dtype=np.uint8)
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return np.full((224, 224, 3), 128, dtype=np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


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

    img_rgb = _load_benchmark_image(category)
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

    if args.compare_correction:
        target_cat = categories[0]
        target_seed = int(seeds[0])
        print("\n" + "-" * 88)
        print(f"Condition Correction Latency Comparison (OFF vs ON) [{target_cat}_seed{target_seed}]")
        print("-" * 88)
        img_rgb = _load_benchmark_image(target_cat)
        pipeline = InspectionPipeline(category=target_cat, seed=target_seed)
        cmp_res = benchmark_correction_comparison(
            pipeline=pipeline,
            clean_image=img_rgb,
            num_warmup=min(3, args.warmup),
            num_runs=min(15, args.runs),
        )
        rows_cmp = [
            ("Clean (Correction OFF)", cmp_res["clean_off"]),
            ("Clean (Correction ON - Nominal Bypass)", cmp_res["clean_on"]),
            ("Mild Gamma Shift (Correction OFF)", cmp_res["degraded_off"]),
            ("Mild Gamma Shift (Correction ON - Active)", cmp_res["degraded_on"]),
        ]
        print(f"{'Condition & Setting':<44} | {'Median (ms)':<12} | {'95th Pct (ms)':<14} | {'FPS':<8}")
        print("-" * 88)
        for lbl, m in rows_cmp:
            print(f"{lbl:<44} | {m['median_ms']:<12.2f} | {m['p95_ms']:<14.2f} | {m['measured_fps']:<8.1f}")
        print("-" * 88)
        print(f"  Clean overhead    : {cmp_res['clean_overhead_ms']:+.2f} ms")
        print(f"  Degraded overhead : {cmp_res['degraded_overhead_ms']:+.2f} ms")

        cmp_csv = out_dir / "latency_correction_comparison.csv"
        lines = ["regime,setting,median_ms,p95_ms,mean_ms,std_ms,measured_fps"]
        for regime, setting, key in [
            ("clean", "off", "clean_off"),
            ("clean", "on", "clean_on"),
            ("gamma_lvl2", "off", "degraded_off"),
            ("gamma_lvl2", "on", "degraded_on"),
        ]:
            m = cmp_res[key]
            lines.append(
                f"{regime},{setting},{m['median_ms']:.2f},{m['p95_ms']:.2f},"
                f"{m['mean_ms']:.2f},{m['std_ms']:.2f},{m['measured_fps']:.2f}"
            )
        cmp_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Saved Correction Latency CSV to: {cmp_csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
