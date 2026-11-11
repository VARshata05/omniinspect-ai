"""Evaluation script for PatchCore anomaly branch on clean test sets.

Fits PatchCore strictly on `patchcore_fit` from `splits/{category}.json` (no leakage),
caches fitted memory banks to disk, evaluates Image AUROC, Pixel AUROC, and CPU
inference latency on the clean test set, and prints a formatted summary table.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Redirect matplotlib config directory to workspace
os.environ.setdefault("MPLCONFIGDIR", str((_REPO_ROOT / "results" / ".matplotlib").resolve()))

import yaml
from src.patchcore_branch.patchcore import PatchCore


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_category(
    category: str,
    config: Dict[str, Any],
    cache_dir: Path,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Fit on patchcore_fit and evaluate on clean test set for a category."""
    splits_dir = Path(config.get("paths", {}).get("splits_dir", "splits"))
    split_file = splits_dir / f"{category}.json"

    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}. Run scripts/make_splits.py first.")

    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    patchcore_fit = split_data.get("patchcore_fit", [])
    test_items = split_data.get("test", [])

    if not patchcore_fit:
        raise ValueError(f"No patchcore_fit items in {split_file}")
    if not test_items:
        raise ValueError(f"No test items in {split_file}")

    pc_cfg = config.get("patchcore", {})
    backbone = pc_cfg.get("backbone", "resnet18")
    layers = pc_cfg.get("layers", ["layer2", "layer3"])
    coreset_ratio = pc_cfg.get("coreset_sampling_ratio", 0.10)
    seed = config.get("system", {}).get("seed", 42)

    cache_name = f"{category}_{backbone}_ratio{int(coreset_ratio * 100)}"

    model = PatchCore(
        backbone_name=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        pretrained=True,
        device="cpu",
        seed=seed,
        cache_dir=cache_dir,
    )

    t_fit_start = time.perf_counter()
    model.fit(
        image_paths=patchcore_fit,
        cache_name=cache_name,
        force_recompute=force_recompute,
    )
    t_fit = time.perf_counter() - t_fit_start

    eval_results = model.evaluate(test_items=test_items, compute_pixel=True)

    return {
        "category": category,
        "backbone": backbone,
        "fit_samples": len(patchcore_fit),
        "coreset_size": model.memory_bank.shape[0] if model.memory_bank is not None else 0,
        "feature_dim": model.memory_bank.shape[1] if model.memory_bank is not None else 0,
        "test_samples": eval_results["num_test_samples"],
        "image_auroc": eval_results["image_auroc"] * 100.0,
        "pixel_auroc": eval_results["pixel_auroc"] * 100.0,
        "cpu_seconds_per_image": eval_results["seconds_per_image"],
        "fps": 1.0 / max(1e-5, eval_results["seconds_per_image"]),
        "fit_time_seconds": t_fit,
    }


def print_evaluation_table(results: List[Dict[str, Any]]) -> None:
    """Print ASCII formatted table of PatchCore benchmark metrics."""
    header = (
        f"{'Category':<12} | {'Backbone':<10} | {'Fit/Test':<10} | "
        f"{'Coreset':<8} | {'Img AUROC':<10} | {'Pix AUROC':<10} | {'CPU s/img':<10} | {'FPS':<6}"
    )
    separator = "-" * len(header)
    print("\n" + separator)
    print("OmniInspect-AI: PatchCore Clean Evaluation Benchmark")
    print(separator)
    print(header)
    print(separator)

    for r in results:
        fit_test = f"{r['fit_samples']}/{r['test_samples']}"
        print(
            f"{r['category']:<12} | {r['backbone']:<10} | {fit_test:<10} | "
            f"{r['coreset_size']:<8} | {r['image_auroc']:>9.2f}% | "
            f"{r['pixel_auroc']:>9.2f}% | {r['cpu_seconds_per_image']:>9.4f}s | {r['fps']:>6.1f}"
        )
    print(separator + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore anomaly branch on clean test sets.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["bottle", "hazelnut", "tile"],
        help="Categories to evaluate.",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--cache-dir", type=str, default="results/cache/patchcore", help="Directory for cached memory banks.")
    parser.add_argument("--output", type=str, default="results/patchcore_eval.json", help="Path to save evaluation JSON.")
    parser.add_argument("--force-recompute", action="store_true", help="Force recomputation of memory bank.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_path = Path(args.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    results = []
    for cat in args.categories:
        print(f"[evaluate_patchcore] Processing category: {cat}...")
        res = evaluate_category(cat, cfg, cache_path, force_recompute=args.force_recompute)
        results.append(res)

    print_evaluation_table(results)

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[evaluate_patchcore] Evaluation results saved to: {out_file.resolve()}\n")


if __name__ == "__main__":
    main()

