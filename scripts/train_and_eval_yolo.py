"""Training and evaluation script for the YOLO known-defect branch.

Trains YOLO detector (YOLOv8n) per (category, seed) on data/yolo/{category}_seed{seed}/,
saves best weights to weights/yolo/{category}_seed{seed}_best.pt, evaluates mAP@0.5 and
mAP@0.5:0.95 via Ultralytics library validation on held-out known-type test images,
and writes resumable per-combo JSONs plus aggregated results/yolo_eval.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str((_REPO_ROOT / "results" / ".matplotlib").resolve()))

import yaml
from src.utils.artifacts import (
    compute_yolo_model_hash,
    get_category_seed_tag,
    load_split_with_hash,
    yolo_dataset_dir,
    yolo_weights_path,
)
from src.yolo_branch.detector import YOLOBranch


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def print_shifts_table(
    category: str,
    seed: int,
    training_info: Dict[str, Any],
    shift_results: Dict[str, Dict[str, float]],
) -> None:
    """Print ASCII summary table of YOLO performance under illumination shift."""
    print("\n" + "=" * 90)
    print(f"OmniInspect-AI: YOLO Known-Defect Branch Benchmark ({category.upper()} | seed={seed})")
    print("=" * 90)
    print(f"Training Time : {training_info['training_time_seconds']:.2f} s ({training_info['training_time_minutes']:.2f} min)")
    print(f"Saved Weights : {training_info['best_weights_path']}")
    print(f"Device / Imgsz: CPU / {training_info.get('imgsz', 416)}")
    print("-" * 90)
    print(f"{'Shift Scenario':<18} | {'mAP@0.5':<12} | {'mAP@0.5:0.95':<14} | {'CPU s/img':<12} | {'FPS':<6}")
    print("-" * 90)

    for shift_name, metrics in shift_results.items():
        print(
            f"{shift_name:<18} | {metrics['map50']:>10.2f}% | "
            f"{metrics['map50_95']:>12.2f}% | {metrics['cpu_seconds_per_image']:>11.4f}s | "
            f"{metrics['fps']:>6.1f}"
        )
    print("=" * 90 + "\n")


def run_single(
    category: str,
    seed: int,
    cfg: Dict[str, Any],
    config_path: str,
    epochs: int,
    imgsz: int,
    batch: int,
    patience: int,
    weights_dir: Path,
    out_dir: Path,
    skip_existing: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Train (or resume) and evaluate YOLO for one (category, seed)."""
    tag = get_category_seed_tag(category, seed)
    splits_dir = Path(cfg.get("paths", {}).get("splits_dir", "splits"))
    _, split_hash = load_split_with_hash(category, seed, splits_dir=splits_dir, verify_hash=True)

    cat_yaml = yolo_dataset_dir(category, seed) / "data.yaml"
    if not cat_yaml.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {cat_yaml}. Run scripts/make_splits.py first.")

    weights_dir.mkdir(parents=True, exist_ok=True)
    save_weights = yolo_weights_path(category, seed, weights_dir=weights_dir)
    per_out = out_dir / f"yolo_eval_{tag}.json"

    conf_thr = float(cfg.get("yolo", {}).get("conf_threshold", 0.25))
    iou_thr = float(cfg.get("yolo", {}).get("iou_threshold", 0.45))

    if skip_existing and not force and per_out.exists() and save_weights.exists():
        with open(per_out, "r", encoding="utf-8") as f:
            cached = json.load(f)
        cur_w_hash = compute_yolo_model_hash(save_weights, conf_thr, iou_thr, imgsz)
        if cached.get("split_hash") == split_hash and cached.get("yolo_model_hash") == cur_w_hash:
            print(f"[train_and_eval_yolo] Resumed cached result for {tag} (split={split_hash[:8]}).")
            return cached

    if skip_existing and not force and save_weights.exists():
        print(f"[train_and_eval_yolo] Found existing weights at {save_weights}; skipping retrain, running eval...")
        detector = YOLOBranch(model_path=str(save_weights), conf_threshold=conf_thr, iou_threshold=iou_thr, imgsz=imgsz, device="cpu")
        train_summary = {
            "training_time_seconds": 0.0,
            "training_time_minutes": 0.0,
            "best_weights_path": str(save_weights),
            "epochs_trained": 0,
            "imgsz": imgsz,
            "resumed_weights": True,
        }
    else:
        print(f"\n[train_and_eval_yolo] Initializing YOLOv8n for {tag}...")
        detector = YOLOBranch(model_path="yolov8n.pt", conf_threshold=conf_thr, iou_threshold=iou_thr, imgsz=imgsz, device="cpu")
        print(f"[train_and_eval_yolo] Training up to {epochs} epochs with patience={patience} (imgsz={imgsz})...")
        train_summary = detector.train(
            data_yaml=cat_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            save_weights_path=save_weights,
            project="runs/yolo",
            name=tag,
            seed=seed,
        )
        train_summary["imgsz"] = imgsz

    print(f"[train_and_eval_yolo] Evaluating held-out test split under clean and shift profiles for {tag}...")
    shift_results = detector.evaluate_shifts(
        category=category,
        seed=seed,
        base_yolo_dir="data/yolo",
        config_path=config_path,
    )

    print_shifts_table(category, seed, train_summary, shift_results)

    yolo_hash = compute_yolo_model_hash(save_weights, conf_thr, iou_thr, imgsz)
    final_payload = {
        "category": category,
        "seed": int(seed),
        "split_hash": split_hash,
        "yolo_model_hash": yolo_hash,
        "training": train_summary,
        "shift_evaluations": shift_results,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(per_out, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"[train_and_eval_yolo] Saved {tag} results to: {per_out.resolve()}")

    return final_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLO known-defect branch.")
    parser.add_argument("--categories", nargs="+", default=None, help="Categories to train/evaluate.")
    parser.add_argument("--category", type=str, default=None, help="Single category alias.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds to train/evaluate.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs (up to 40).")
    parser.add_argument("--imgsz", type=int, default=416, help="Image resolution.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience.")
    parser.add_argument("--weights-dir", type=str, default="weights/yolo", help="Directory to save weights.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory to save evaluation JSONs.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already trained/evaluated combos matching hashes.")
    parser.add_argument("--force", action="store_true", help="Force retraining even if weights/eval exist.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.categories:
        categories = args.categories
    elif args.category:
        categories = [args.category]
    else:
        categories = cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])

    seeds = args.seeds or cfg.get("system", {}).get("seeds", [cfg.get("system", {}).get("seed", 42)])
    weights_dir = Path(args.weights_dir)
    out_dir = Path(args.output_dir)

    all_results: List[Dict[str, Any]] = []
    for cat in categories:
        for seed in seeds:
            res = run_single(
                category=cat,
                seed=seed,
                cfg=cfg,
                config_path=args.config,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                patience=args.patience,
                weights_dir=weights_dir,
                out_dir=out_dir,
                skip_existing=args.skip_existing,
                force=args.force,
            )
            all_results.append(res)

    agg_out = out_dir / "yolo_eval.json"
    with open(agg_out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[train_and_eval_yolo] Saved aggregated YOLO results to: {agg_out.resolve()}\n")


if __name__ == "__main__":
    main()
