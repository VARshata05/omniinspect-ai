"""Build the OmniInspect-AI feature table.

For every val and test image under every shift × level combination, runs both
branches and writes one row to a parquet file.

Output
------
  results/feature_table.parquet   – full table (all categories × shifts × levels)

Row cache
---------
  results/cache/feature_table/{category}_{shift}_{level}_{image_hash}.pkl
  Cached rows are skipped on reruns → only new combinations are computed.

Usage
-----
  python scripts/build_feature_table.py --categories bottle hazelnut tile [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Repo root on sys.path so src.* imports work from any cwd
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

import yaml

from src.patchcore_branch import PatchCore
from src.yolo_branch import YOLOBranch
from src.feature_table import build_row
from src.shifts import apply_shift

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_config() -> Dict[str, Any]:
    cfg_path = _REPO_ROOT / "configs" / "config.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _load_split(category: str) -> Dict[str, Any]:
    split_path = _REPO_ROOT / "splits" / f"{category}.json"
    with open(split_path) as f:
        return json.load(f)


def _load_image(path: str) -> Optional[np.ndarray]:
    """Load image as uint8 RGB numpy array; return None if file missing."""
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _row_cache_key(category: str, image_id: str, shift_name: str, level: int) -> str:
    """Deterministic cache key for one (image, shift, level) combination."""
    raw = f"{category}|{image_id}|{shift_name}|{level}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _save_row_cache(cache_dir: Path, key: str, row: Dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_dir / f"{key}.pkl", "wb") as f:
        pickle.dump(row, f, protocol=pickle.HIGHEST_PROTOCOL)


def _load_row_cache(cache_dir: Path, key: str) -> Optional[Dict[str, Any]]:
    p = cache_dir / f"{key}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Normal-val calibration statistics
# ---------------------------------------------------------------------------

def _compute_normal_val_stats(
    pc: PatchCore, split_data: Dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Run PatchCore on all normal_val images; return (scores, embeddings).

    normal_val is a list of path strings (relative to repo root).
    """
    scores, embeddings = [], []
    for item in split_data["normal_val"]:
        # normal_val items are plain path strings, not dicts
        img_rel = item if isinstance(item, str) else item["image"]
        img_path = str(_REPO_ROOT / img_rel)
        img = _load_image(img_path)
        if img is None:
            continue
        pred = pc.predict(img)
        scores.append(pred["image_score"])
        embeddings.append(pred["global_embedding"])
    return np.array(scores, dtype=np.float32), np.array(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# Shift grid
# ---------------------------------------------------------------------------

def _get_shift_grid(cfg: Dict[str, Any]) -> List[tuple[str, int]]:
    """Return all (shift_name, level) pairs from config, including (clean, 0)."""
    sev = cfg["shifts"]["severity_levels"]
    pairs: List[tuple[str, int]] = []
    for shift_name, levels in sev.items():
        for lvl in sorted(levels.keys()):
            pairs.append((shift_name, int(lvl)))
    return pairs


def _apply_shift_safe(image: np.ndarray, shift_name: str, level: int, seed: int) -> np.ndarray:
    """Apply shift; level 0 returns the original array unchanged."""
    try:
        result = apply_shift(image, shift_name, level, seed=seed)
        if result is None:
            return image
        return np.asarray(result, dtype=np.uint8)
    except Exception:
        return image


# ---------------------------------------------------------------------------
# Per-category processing
# ---------------------------------------------------------------------------

def process_category(
    category: str,
    cfg: Dict[str, Any],
    force: bool = False,
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """Build all rows for one category.  Returns list of row dicts."""

    seed = int(cfg["system"]["seed"])
    cache_dir = _REPO_ROOT / "results" / "cache" / "feature_table" / category

    split_data = _load_split(category)

    # --- Load / fit PatchCore ---
    pc = PatchCore(
        backbone_name=cfg["patchcore"]["backbone"],
        layers=cfg["patchcore"]["layers"],
        coreset_sampling_ratio=float(cfg["patchcore"]["coreset_sampling_ratio"]),
        num_neighbors=int(cfg["patchcore"]["num_neighbors"]),
        seed=seed,
        cache_dir=str(_REPO_ROOT / "results" / "cache" / "patchcore"),
    )
    pc_cache_name = f"{category}_{cfg['patchcore']['backbone']}_ratio10"
    cache_file = _REPO_ROOT / "results" / "cache" / "patchcore" / f"{pc_cache_name}.pt"

    if cache_file.exists():
        pc.load_memory_bank(cache_file)
        if not quiet:
            print(f"[{category}] PatchCore memory bank loaded from cache.")
    else:
        if not quiet:
            print(f"[{category}] Fitting PatchCore on patchcore_fit images...")
        # patchcore_fit items are plain path strings relative to repo root
        fit_paths = [
            str(_REPO_ROOT / (item if isinstance(item, str) else item["image"]))
            for item in split_data["patchcore_fit"]
        ]
        pc.fit(fit_paths, cache_name=pc_cache_name)
        if not quiet:
            print(f"[{category}] PatchCore fitted ({len(fit_paths)} images).")

    # --- Normal-val calibration ---
    if not quiet:
        print(f"[{category}] Computing normal_val calibration statistics...")
    nv_scores, nv_embeddings = _compute_normal_val_stats(pc, split_data)
    if not quiet:
        print(f"[{category}] normal_val: {len(nv_scores)} scores, mean={np.mean(nv_scores):.4f}, std={np.std(nv_scores):.4f}")

    # --- Load / fit YOLO ---
    yolo_weights = _REPO_ROOT / "weights" / "yolo" / f"{category}_best.pt"
    # Use trained weights if available, else fall back to base yolov8n
    model_path = str(yolo_weights) if yolo_weights.exists() else str(_REPO_ROOT / "yolov8n.pt")
    yolo = YOLOBranch(
        model_path=model_path,
        conf_threshold=float(cfg["yolo"]["conf_threshold"]),
        iou_threshold=float(cfg["yolo"]["iou_threshold"]),
    )
    if yolo_weights.exists():
        if not quiet:
            print(f"[{category}] YOLO weights loaded: {yolo_weights.name}.")
    else:
        if not quiet:
            print(f"[{category}] WARNING: YOLO weights not found at {yolo_weights}. Using base yolov8n.")

    # --- Build shift grid ---
    shift_grid = _get_shift_grid(cfg)
    if not quiet:
        print(f"[{category}] Shift grid: {len(shift_grid)} combinations "
              f"({len(set(s for s,_ in shift_grid))} shifts × levels).")

    # --- Collect val + test images ---
    eval_items = []
    for item in split_data.get("val", []):
        item = dict(item, split="val")
        eval_items.append(item)
    for item in split_data.get("test", []):
        item = dict(item, split="test")
        eval_items.append(item)

    if not quiet:
        print(f"[{category}] Evaluating {len(eval_items)} images × {len(shift_grid)} shift combos "
              f"= {len(eval_items) * len(shift_grid)} rows.")

    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    n_cached = 0
    n_computed = 0

    for shift_name, level in shift_grid:
        for item in eval_items:
            img_path_str = str(_REPO_ROOT / item["image"])
            image_id = item["image"]  # relative path as ID

            cache_key = _row_cache_key(category, image_id, shift_name, level)

            # Try row cache first (unless --force)
            if not force:
                cached = _load_row_cache(cache_dir, cache_key)
                if cached is not None:
                    rows.append(cached)
                    n_cached += 1
                    continue

            # Load + shift image
            img = _load_image(img_path_str)
            if img is None:
                if not quiet:
                    print(f"  WARNING: cannot load {img_path_str}, skipping.")
                continue

            shifted = _apply_shift_safe(img, shift_name, level, seed)

            # Branch inference
            yolo_pred = yolo.predict(shifted)
            pc_pred = pc.predict(shifted)

            label_str = "defective" if item.get("label", 0) == 1 else "good"
            novelty = item.get("novelty", "good")

            row = build_row(
                image_id=image_id,
                split=item["split"],
                category=category,
                seed=seed,
                label=label_str,
                defect_type=item.get("defect_type", "good"),
                novelty=novelty,
                shift_name=shift_name,
                shift_level=level,
                image=shifted,
                yolo_pred=yolo_pred,
                pc_pred=pc_pred,
                normal_val_scores=nv_scores,
                normal_val_embeddings=nv_embeddings,
            )

            _save_row_cache(cache_dir, cache_key, row)
            rows.append(row)
            n_computed += 1

    elapsed = time.perf_counter() - t0
    expected_rows = len(eval_items) * len(shift_grid)
    if not quiet:
        print(f"[{category}] Done: {len(rows)}/{expected_rows} rows "
              f"({n_cached} cached, {n_computed} computed) in {elapsed:.1f}s.")

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build OmniInspect-AI feature table.")
    parser.add_argument(
        "--categories", nargs="+", default=["bottle"],
        help="Categories to include (default: bottle)."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute all rows, ignoring the row cache."
    )
    parser.add_argument(
        "--output", default="results/feature_table.parquet",
        help="Output parquet file path."
    )
    args = parser.parse_args()

    cfg = _load_config()
    all_rows: List[Dict[str, Any]] = []

    for cat in args.categories:
        print(f"\n{'='*60}")
        print(f"Category: {cat}")
        print("=" * 60)
        rows = process_category(cat, cfg, force=args.force)
        all_rows.extend(rows)

    if not all_rows:
        print("No rows produced. Check that splits and images exist.")
        sys.exit(1)

    # --- Write parquet ---
    out_path = _REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(all_rows)
    pq.write_table(table, str(out_path), compression="snappy")

    # --- Summary table ---
    print(f"\n{'='*70}")
    print(f"OmniInspect-AI Feature Table Summary")
    print("=" * 70)
    print(f"Output : {out_path}")
    print(f"Total rows : {len(all_rows)}")
    print(f"Columns    : {len(table.schema)}")
    print(f"Schema     : {', '.join(table.schema.names)}")
    print()

    # Row count per category × split
    import collections
    counter = collections.Counter(
        (r["category"], r["split"]) for r in all_rows
    )
    print(f"{'Category':<14} {'Split':<8} {'Rows':>8}")
    print("-" * 32)
    for (cat, split), cnt in sorted(counter.items()):
        print(f"{cat:<14} {split:<8} {cnt:>8}")

    # Row count verification
    print()
    shift_grid_len = len(_get_shift_grid(cfg))
    print("Row-count verification (expected = #eval_images × #shift_combos):")
    print("-" * 50)
    all_ok = True
    for cat in args.categories:
        split_data = _load_split(cat)
        n_eval = len(split_data.get("val", [])) + len(split_data.get("test", []))
        expected = n_eval * shift_grid_len
        actual = sum(1 for r in all_rows if r["category"] == cat)
        status = "OK" if actual == expected else "MISMATCH"
        if status == "MISMATCH":
            all_ok = False
        print(f"  {cat:<14}: expected {expected:>5}, got {actual:>5}  [{status}]")

    print()
    if all_ok:
        print("✓ All row counts match.")
    else:
        print("✗ Row count mismatch — check warnings above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
