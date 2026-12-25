"""Evaluation script for PatchCore anomaly branch on clean test sets.

Fits PatchCore strictly on `patchcore_fit` from `splits/{category}_seed{seed}.json`
(zero data leakage), caches fitted memory banks keyed by split hash and model hash,
evaluates Image AUROC, Pixel AUROC, and CPU inference latency per (category, seed),
and writes resumable per-combo JSONs plus aggregated results/patchcore_eval.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str((_REPO_ROOT / "results" / ".matplotlib").resolve()))

import yaml
from src.patchcore_branch.patchcore import PatchCore
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    get_category_seed_tag,
    load_split_with_hash,
    patchcore_cache_filename,
)


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_category(
    category: str,
    seed: int,
    config: Dict[str, Any],
    cache_dir: Path,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Fit on patchcore_fit and evaluate on clean test set for (category, seed)."""
    splits_dir = Path(config.get("paths", {}).get("splits_dir", "splits"))
    split_data, split_hash = load_split_with_hash(category, seed, splits_dir=splits_dir, verify_hash=True)

    patchcore_fit = split_data.get("patchcore_fit", [])
    test_items = split_data.get("test", [])
    if not patchcore_fit or not test_items:
        raise ValueError(f"Missing patchcore_fit or test items in {category}_seed{seed}")

    pc_cfg = config.get("patchcore", {})
    backbone = pc_cfg.get("backbone", "resnet18")
    layers = list(pc_cfg.get("layers", ["layer2", "layer3"]))
    coreset_ratio = float(pc_cfg.get("coreset_sampling_ratio", 0.10))
    num_neighbors = int(pc_cfg.get("num_neighbors", 3))

    model = PatchCore(
        backbone_name=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
        pretrained=True,
        device="cpu",
        seed=seed,
        cache_dir=cache_dir,
    )

    model_cfg_hash = compute_patchcore_config_hash(
        backbone_name=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
        seed=seed,
        pretrained=True,
    )
    cache_name = patchcore_cache_filename(
        category=category,
        seed=seed,
        backbone_name=backbone,
        coreset_sampling_ratio=coreset_ratio,
        split_hash=split_hash,
        model_cfg_hash=model_cfg_hash,
    )

    t_fit_start = time.perf_counter()
    model.fit(
        image_paths=patchcore_fit,
        cache_name=cache_name,
        force_recompute=force_recompute,
        split_hash=split_hash,
    )
    t_fit = time.perf_counter() - t_fit_start

    eval_results = model.evaluate(test_items=test_items, compute_pixel=True)

    return {
        "category": category,
        "seed": int(seed),
        "split_hash": split_hash,
        "model_hash": model.get_model_hash(),
        "cache_file": str(model.cache_file_used) if model.cache_file_used else "",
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
        f"{'Category':<10} | {'Seed':<5} | {'Backbone':<9} | {'Fit/Test':<9} | "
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
            f"{r['category']:<10} | {r['seed']:<5} | {r['backbone']:<9} | {fit_test:<9} | "
            f"{r['coreset_size']:<8} | {r['image_auroc']:>9.2f}% | "
            f"{r['pixel_auroc']:>9.2f}% | {r['cpu_seconds_per_image']:>9.4f}s | {r['fps']:>6.1f}"
        )
    print(separator + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore anomaly branch on clean test sets.")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to evaluate (default: dataset.eval_categories from config.yaml).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds to evaluate (default: system.seeds from config.yaml).",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--cache-dir", type=str, default="results/cache/patchcore", help="Directory for cached memory banks.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory to save per-combo and aggregated JSONs.")
    parser.add_argument("--force-recompute", action="store_true", help="Force recomputation of memory bank and evaluation.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip (category, seed) if eval JSON matches current split hash.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    categories = args.categories or cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])
    seeds = args.seeds or cfg.get("system", {}).get("seeds", [42])
    splits_dir = Path(cfg.get("paths", {}).get("splits_dir", "splits"))
    cache_path = Path(args.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for cat in categories:
        for seed in seeds:
            tag = get_category_seed_tag(cat, seed)
            per_out = out_dir / f"patchcore_eval_{tag}.json"
            _, split_hash = load_split_with_hash(cat, seed, splits_dir=splits_dir, verify_hash=True)

            if args.skip_existing and not args.force_recompute and per_out.exists():
                with open(per_out, "r", encoding="utf-8") as f:
                    cached_res = json.load(f)
                if cached_res.get("split_hash") == split_hash and Path(cached_res.get("cache_file", "")).exists():
                    print(f"[evaluate_patchcore] Resumed cached result for {tag} (split={split_hash[:8]}).")
                    results.append(cached_res)
                    continue

            print(f"[evaluate_patchcore] Processing {tag} (split={split_hash[:8]})...")
            res = evaluate_category(cat, seed, cfg, cache_path, force_recompute=args.force_recompute)
            with open(per_out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            results.append(res)

    print_evaluation_table(results)

    agg_file = out_dir / "patchcore_eval.json"
    with open(agg_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[evaluate_patchcore] Saved aggregated results to: {agg_file.resolve()}\n")


if __name__ == "__main__":
    main()
