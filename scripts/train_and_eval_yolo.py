"""Training and evaluation script for the YOLO known-defect branch.

Trains YOLO detector (YOLOv8n) on the generated dataset (known defect classes only),
saves best weights to weights/yolo/{category}_best.pt, evaluates mAP@0.5 and
mAP@0.5:0.95 via Ultralytics library validation on held-out known-type test images
(clean and under each illumination shift level), and reports CPU inference latency.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Ensure matplotlib uses a writable workspace directory
os.environ.setdefault("MPLCONFIGDIR", str((_REPO_ROOT / "results" / ".matplotlib").resolve()))

import yaml
from src.yolo_branch.detector import YOLOBranch


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def print_shifts_table(category: str, training_info: Dict[str, Any], shift_results: Dict[str, Dict[str, float]]) -> None:
    """Print ASCII summary table of YOLO performance under illumination shift."""
    print("\n" + "=" * 90)
    print(f"OmniInspect-AI: YOLO Known-Defect Branch Benchmark ({category.upper()})")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLO known-defect branch.")
    parser.add_argument("--category", type=str, default="bottle", help="Category to train/evaluate.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml.")
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs (up to 40).")
    parser.add_argument("--imgsz", type=int, default=416, help="Image resolution (416, or fallback 320).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience.")
    parser.add_argument("--weights-dir", type=str, default="weights/yolo", help="Directory to save weights.")
    parser.add_argument("--output", type=str, default="results/yolo_eval.json", help="Path to save evaluation JSON.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("system", {}).get("seed", 42)

    cat_yaml = Path("data/yolo") / args.category / "data.yaml"
    if not cat_yaml.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {cat_yaml}. Run scripts/make_splits.py first.")

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    save_weights = weights_dir / f"{args.category}_best.pt"

    print(f"\n[train_and_eval_yolo] Initializing YOLOv8n detector for category '{args.category}'...")
    detector = YOLOBranch(model_path="yolov8n.pt", imgsz=args.imgsz, device="cpu")

    print(f"[train_and_eval_yolo] Training up to {args.epochs} epochs with patience={args.patience} (imgsz={args.imgsz})...")
    train_summary = detector.train(
        data_yaml=cat_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        save_weights_path=save_weights,
        project="runs/yolo",
        name=args.category,
        seed=seed,
    )
    train_summary["imgsz"] = args.imgsz

    print(f"\n[train_and_eval_yolo] Training complete in {train_summary['training_time_seconds']:.2f}s.")
    print(f"[train_and_eval_yolo] Evaluating held-out test split under clean and shift profiles via library validator...")

    shift_results = detector.evaluate_shifts(
        category=args.category,
        base_yolo_dir="data/yolo",
        config_path=args.config,
    )

    print_shifts_table(args.category, train_summary, shift_results)

    final_payload = {
        "category": args.category,
        "training": train_summary,
        "shift_evaluations": shift_results,
    }

    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    print(f"[train_and_eval_yolo] Saved full results to: {out_file.resolve()}\n")


if __name__ == "__main__":
    main()

