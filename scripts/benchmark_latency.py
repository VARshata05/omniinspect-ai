#!/usr/bin/env python3
"""CPU Latency and Throughput Benchmarking CLI for OmniInspect-AI.

Measures median and 95th percentile CPU execution latencies across:
1. YOLO detection branch
2. PatchCore anomaly localization branch
3. Condition estimation & multimodal fusion layer
4. Total end-to-end inspection pipeline

Prints CPU hardware details, storage footprint, and honest FPS.
Saves results to results/latency_benchmark.csv and results/tables/latency_summary.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

# Ensure project root is on sys.path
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark CPU latency and memory footprint for OmniInspect-AI."
    )
    parser.add_argument(
        "--category",
        type=str,
        default="bottle",
        help="MVTec object category to evaluate (default: bottle).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=30,
        help="Number of timed benchmark repetitions (default: 30).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of untimed warmup iterations (default: 5).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to test image (default: data/mvtec/<category>/test/good/000.png).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(_REPO_ROOT / "results" / "latency_benchmark.csv"),
        help="Destination path for benchmark metrics CSV.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=str(_REPO_ROOT / "results" / "tables" / "latency_summary.md"),
        help="Destination path for formatted Markdown summary.",
    )
    parser.add_argument(
        "--compare-correction",
        action="store_true",
        help="Also benchmark and report end-to-end latency with condition correction OFF vs ON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("=" * 80)
    print("OmniInspect-AI: CPU Latency & Throughput Benchmark")
    print("=" * 80)

    # 1. Print CPU hardware information
    sys_info = get_cpu_info()
    print("\n[Hardware Profile]")
    print(f"  CPU Model       : {sys_info['cpu_model']}")
    print(f"  Logical Cores   : {sys_info['logical_cores']}")
    print(f"  OS Platform     : {sys_info['platform']}")
    print(f"  Architecture    : {sys_info['architecture']}")
    print(f"  Python Version  : {sys_info['python_version']}")

    # 2. Print Model File Sizes
    sizes = get_model_file_sizes(category=args.category)
    print("\n[Model Storage Footprint]")
    print(f"  YOLO Weights    : {sizes['yolo_mb']} MB ({Path(sizes['yolo_file']).name})")
    print(f"  PatchCore Cache : {sizes['patchcore_mb']} MB ({Path(sizes['patchcore_file']).name})")
    print(f"  Total Footprint : {sizes['total_mb']} MB")

    # 3. Resolve benchmark image
    if args.image:
        img_path = Path(args.image)
    else:
        img_path = _REPO_ROOT / "data" / "mvtec" / args.category / "test" / "good" / "000.png"

    if not img_path.exists():
        print(f"Warning: Benchmark image not found at {img_path}. Creating synthetic fallback frame.")
        import numpy as np
        img_rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
    else:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image at {img_path}")
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    print(f"\n[Test Image Profile]")
    print(f"  Image Path      : {img_path}")
    print(f"  Resolution      : {img_rgb.shape[1]}x{img_rgb.shape[0]} ({img_rgb.shape[2]} channels)")

    # 4. Load Pipeline (no retraining)
    print("\nInitializing cached inspection pipeline...")
    pipeline = InspectionPipeline(category=args.category)

    # 5. Execute benchmark
    print(f"Executing {args.warmup} warmup iterations + {args.runs} timed runs...")
    data = benchmark_pipeline_latency(
        pipeline=pipeline,
        image=img_rgb,
        num_warmup=args.warmup,
        num_runs=args.runs,
    )

    # 6. Print Results Table
    stages = data["stages"]
    print("\n" + "-" * 88)
    print(
        f"{'Pipeline Stage':<28} | {'Median (ms)':<12} | {'95th Pct (ms)':<14} | "
        f"{'Mean ± Std (ms)':<16} | {'FPS':<8}"
    )
    print("-" * 88)

    labels = {
        "yolo_branch": "1. YOLO Known Defect",
        "patchcore_branch": "2. PatchCore Anomaly",
        "fusion_and_condition": "3. Condition & Fusion",
        "total_pipeline": "4. Total End-to-End",
    }

    for key, metrics in stages.items():
        lbl = labels.get(key, key)
        mean_std = f"{metrics['mean_ms']:.1f} ± {metrics['std_ms']:.1f}"
        print(
            f"{lbl:<28} | {metrics['median_ms']:<12.2f} | {metrics['p95_ms']:<14.2f} | "
            f"{mean_std:<16} | {metrics['measured_fps']:<8.1f}"
        )
    print("-" * 88)

    # 7. Print Honest Assessment
    print("\n[Honest Latency & Real-Time Assessment]")
    print(f"  Measured Pipeline FPS : {data['measured_fps']:.1f} FPS")
    print(f"  Median Total Latency  : {stages['total_pipeline']['median_ms']:.1f} ms")
    print(f"  95th Pct Total Latency: {stages['total_pipeline']['p95_ms']:.1f} ms")
    print(f"  30 FPS Real-Time Claim: {'VERIFIED' if data['is_realtime_30fps'] else 'NOT CLAIMED'}")
    print(f"\n  Assessment: {data['honest_assessment']}")

    # 8. Save CSV and Markdown
    csv_p, md_p = save_latency_results(
        benchmark_data=data,
        output_csv=args.output_csv,
        output_md=args.output_md,
    )
    print(f"\nSaved CSV results to: {csv_p}")
    print(f"Saved Markdown summary to: {md_p}")

    # 9. Optional Feature 2 Correction Latency Comparison (OFF vs ON)
    if args.compare_correction:
        print("\n" + "-" * 88)
        print("Condition Correction Latency Comparison (OFF vs ON)")
        print("-" * 88)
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

        cmp_csv = _REPO_ROOT / "results" / "latency_correction_comparison.csv"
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

    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())

