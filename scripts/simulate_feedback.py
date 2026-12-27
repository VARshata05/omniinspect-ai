"""Generate simulated reviewer heatmap feedback strictly from TRAIN/VAL splits.

Zero-leakage guarantee:
- Only images from `yolo_train`, `val`, and `normal_val` in `splits/<category>.json`
  are ever used. Test-split images (`split == 'test'`) are strictly excluded.
- Records are marked with `is_simulated=True` in both Parquet rows and schema metadata.

Usage:
    python scripts/simulate_feedback.py --category bottle --noise-rate 0.05 --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.feedback import FeedbackStore, load_feedback_config, split_into_quadrant_boxes
from src.patchcore_branch import PatchCore
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    load_split_with_hash,
    resolve_patchcore_cache_file,
)


def _load_mask_for_image(image_rel_path: str, category: str, target_hw: Tuple[int, int]) -> np.ndarray:
    """Load ground-truth binary mask (H, W) for a defective image, or zeros for good images."""
    p = Path(image_rel_path)
    parts = list(p.parts)
    h, w = target_hw
    if "good" in parts:
        return np.zeros((h, w), dtype=np.uint8)

    try:
        idx = parts.index("test")
        parts[idx] = "ground_truth"
        parts[-1] = parts[-1].replace(".png", "_mask.png")
        mask_path = _REPO_ROOT / Path(*parts)
        if mask_path.exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                return (m > 0).astype(np.uint8)
    except ValueError:
        pass
    return np.zeros((h, w), dtype=np.uint8)


def simulate_feedback(
    category: str = "bottle",
    noise_rate: float = 0.05,
    seed: int = 42,
    output_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Generate deterministic simulated quadrant feedback strictly from train/val splits."""
    with open(_REPO_ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fb_cfg = load_feedback_config(_REPO_ROOT / "configs" / "config.yaml")
    grid_size = int(fb_cfg.get("grid_size", 4))
    store_path = output_path or (_REPO_ROOT / fb_cfg.get("store_path", "data/feedback/feedback.parquet"))

    split_data, split_hash = load_split_with_hash(
        category=category,
        seed=int(seed),
        splits_dir=_REPO_ROOT / "splits",
        verify_hash=True,
    )

    test_images = {x["image"] for x in split_data.get("test", [])}

    # Collect strictly TRAIN / VAL images (zero test-split overlap)
    candidates: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for item in split_data.get("val", []):
        img_id = item["image"]
        if img_id not in seen:
            candidates.append((img_id, "val"))
            seen.add(img_id)
    for item in split_data.get("yolo_train", []):
        img_id = item["image"]
        if img_id not in seen:
            candidates.append((img_id, "train"))
            seen.add(img_id)
    for img_id in split_data.get("normal_val", [])[:8]:
        if img_id not in seen:
            candidates.append((img_id, "train"))
            seen.add(img_id)

    candidate_ids = {c[0] for c in candidates}
    assert candidate_ids.isdisjoint(test_images), (
        f"Leakage detected: {candidate_ids & test_images} overlap with test split!"
    )

    pc_cfg = cfg.get("patchcore", {})
    backbone = pc_cfg.get("backbone", "resnet18")
    layers = list(pc_cfg.get("layers", ["layer2", "layer3"]))
    coreset_ratio = float(pc_cfg.get("coreset_sampling_ratio", 0.10))
    num_neighbors = int(pc_cfg.get("num_neighbors", 3))
    cache_dir = _REPO_ROOT / "results" / "cache" / "patchcore"
    cfg_hash = compute_patchcore_config_hash(
        backbone_name=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
        seed=int(seed),
        pretrained=True,
    )
    cache_file = resolve_patchcore_cache_file(
        category=category,
        seed=int(seed),
        backbone_name=backbone,
        coreset_sampling_ratio=coreset_ratio,
        split_hash=split_hash,
        model_cfg_hash=cfg_hash,
        cache_dir=cache_dir,
    )

    pc = PatchCore(backbone_name=backbone, layers=layers, cache_dir=str(cache_dir), seed=int(seed), device="cpu")
    if not pc.load_memory_bank(
        cache_file,
        expected_split_hash=split_hash or None,
        expected_model_config_hash=cfg_hash,
    ):
        raise FileNotFoundError(f"PatchCore cache file not found or hash mismatch: {cache_file}")

    rng = np.random.default_rng(seed)
    reviewer_styles = [
        ("sim_reviewer_strict", 0.35, 0.65, 0.02),
        ("sim_reviewer_sensitive", 0.50, 0.80, 0.01),
    ]

    if overwrite and store_path.exists():
        store_path.unlink()

    store = FeedbackStore(store_path=store_path, grid_size=grid_size)
    now_iso = datetime.now(timezone.utc).isoformat()
    records: List[Dict[str, Any]] = []

    for img_idx, (img_rel, split_name) in enumerate(candidates):
        full_path = _REPO_ROOT / img_rel
        bgr = cv2.imread(str(full_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        pred = pc.predict(rgb, target_size=(h, w))
        amap = pred["anomaly_map"]
        norm_map = (amap - amap.min()) / max(1e-6, amap.max() - amap.min())
        gt_mask = _load_mask_for_image(img_rel, category, (h, w))
        boxes = split_into_quadrant_boxes(h, w, grid_size)

        # Assign both simulated reviewer styles across samples so styles are well represented
        reviewer_id, remove_thr, emph_thr, gt_thr = reviewer_styles[img_idx % len(reviewer_styles)]

        for q_idx, (y1, y2, x1, x2) in enumerate(boxes):
            heat_mean = float(np.mean(norm_map[y1:y2, x1:x2]))
            gt_frac = float(np.mean(gt_mask[y1:y2, x1:x2]))

            if gt_frac <= 1e-4 and heat_mean >= remove_thr:
                label = -1  # Remove false hot spot on background
            elif gt_frac >= gt_thr and heat_mean < emph_thr:
                label = 1   # Emphasize under-weighted true defect quadrant
            else:
                label = 0   # Leave as is

            if noise_rate > 0.0 and rng.random() < noise_rate:
                choices = [lbl for lbl in (-1, 0, 1) if lbl != label]
                label = int(rng.choice(choices))

            records.append({
                "image_id": img_rel,
                "quadrant_idx": q_idx,
                "row": q_idx // grid_size,
                "col": q_idx % grid_size,
                "label": label,
                "timestamp": now_iso,
                "reviewer_id": reviewer_id,
                "split": split_name,
                "is_simulated": True,
            })

    written = store.append(
        records,
        is_simulated=True,
        extra_metadata={"source": "simulated_train_val_only", "category": category},
    )

    counts = {lbl: sum(1 for r in records if r["label"] == lbl) for lbl in (-1, 0, 1)}
    return {
        "store_path": str(store_path),
        "num_images": len(candidates),
        "num_records_written": written,
        "label_counts": counts,
        "is_simulated": True,
        "reviewer_styles": [s[0] for s in reviewer_styles],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Simulate reviewer heatmap feedback strictly from train/val splits."
    )
    parser.add_argument("--category", default="bottle", help="MVTec category (default: bottle).")
    parser.add_argument("--noise-rate", type=float, default=0.05, help="Label flip noise rate (default: 0.05).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--output", default=None, help="Optional override output Parquet path.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing feedback store before writing simulated records.",
    )
    args = parser.parse_args()

    summary = simulate_feedback(
        category=args.category,
        noise_rate=args.noise_rate,
        seed=args.seed,
        output_path=Path(args.output) if args.output else None,
        overwrite=args.overwrite,
    )
    print("=" * 72)
    print("OmniInspect-AI Feature 1: Simulated Reviewer Feedback (TRAIN/VAL ONLY)")
    print("=" * 72)
    print(f"  Store Path      : {summary['store_path']}")
    print(f"  Source Images   : {summary['num_images']} (train/val only; zero test leakage)")
    print(f"  Records Written : {summary['num_records_written']}")
    print(f"  Label Counts    : Remove(-1)={summary['label_counts'][-1]}, Leave(0)={summary['label_counts'][0]}, Emphasize(+1)={summary['label_counts'][1]}")
    print(f"  Reviewer Styles : {', '.join(summary['reviewer_styles'])}")
    print(f"  Data Provenance : SIMULATED (is_simulated={summary['is_simulated']})")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
