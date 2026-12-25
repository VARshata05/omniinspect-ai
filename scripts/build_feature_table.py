"""Build the OmniInspect-AI feature tables per (category, seed).

For every val and test image under every shift × level combination, runs both
branches and writes:
  - Per-(category, seed) table: results/feature_table_{category}_seed{seed}.parquet
  - Aggregated table (optional / default): results/feature_table.parquet

Row cache:
  results/cache/feature_table/{category}_seed{seed}/{cache_key}.pkl
  where cache_key = sha256(category|seed|split_hash|pc_model_hash|yolo_model_hash|image_id|shift_name|level).
  Any change to splits, PatchCore bank/config, or YOLO weights invalidates old cache keys automatically.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

import yaml

from src.feature_table import build_row
from src.patchcore_branch import PatchCore
from src.shifts import apply_shift
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    compute_yolo_model_hash,
    feature_table_path,
    get_category_seed_tag,
    load_split_with_hash,
    patchcore_cache_filename,
    yolo_weights_path,
)
from src.yolo_branch import YOLOBranch


def _load_config() -> Dict[str, Any]:
    cfg_path = _REPO_ROOT / "configs" / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_image(path: str) -> Optional[np.ndarray]:
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _row_cache_key(
    category: str,
    seed: int,
    split_hash: str,
    pc_model_hash: str,
    yolo_model_hash: str,
    image_id: str,
    shift_name: str,
    level: int,
) -> str:
    """Deterministic cache key bound to split_hash and both model hashes."""
    raw = (
        f"{category}|{int(seed)}|{split_hash}|{pc_model_hash}|{yolo_model_hash}|"
        f"{image_id}|{shift_name}|{int(level)}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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


def _compute_normal_val_stats(
    pc: PatchCore, split_data: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    scores, embeddings = [], []
    for item in split_data["normal_val"]:
        img_rel = item if isinstance(item, str) else item["image"]
        img_path = str(_REPO_ROOT / img_rel)
        img = _load_image(img_path)
        if img is None:
            continue
        pred = pc.predict(img)
        scores.append(pred["image_score"])
        embeddings.append(pred["global_embedding"])
    return np.array(scores, dtype=np.float32), np.array(embeddings, dtype=np.float32)


def _get_shift_grid(cfg: Dict[str, Any]) -> List[Tuple[str, int]]:
    sev = cfg["shifts"]["severity_levels"]
    pairs: List[Tuple[str, int]] = []
    for shift_name, levels in sev.items():
        for lvl in sorted(levels.keys()):
            pairs.append((shift_name, int(lvl)))
    return pairs


def _apply_shift_safe(image: np.ndarray, shift_name: str, level: int, seed: int) -> np.ndarray:
    try:
        result = apply_shift(image, shift_name, level, seed=seed)
        if result is None:
            return image
        return np.asarray(result, dtype=np.uint8)
    except Exception:
        return image


def process_category_seed(
    category: str,
    seed: int,
    cfg: Dict[str, Any],
    force: bool = False,
    skip_existing: bool = False,
    quiet: bool = False,
    results_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build (or resume) all feature table rows for one (category, seed)."""
    res_dir = results_dir or (_REPO_ROOT / "results")
    splits_dir = _REPO_ROOT / cfg.get("paths", {}).get("splits_dir", "splits")
    tag = get_category_seed_tag(category, seed)

    split_data, split_hash = load_split_with_hash(category, seed, splits_dir=splits_dir, verify_hash=True)

    # --- Load / fit PatchCore with split + model hash validation ---
    pc_cfg = cfg["patchcore"]
    backbone = pc_cfg["backbone"]
    layers = list(pc_cfg["layers"])
    coreset_ratio = float(pc_cfg["coreset_sampling_ratio"])
    num_neighbors = int(pc_cfg["num_neighbors"])
    pc_cache_dir = res_dir / "cache" / "patchcore"

    pc = PatchCore(
        backbone_name=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
        seed=seed,
        cache_dir=str(pc_cache_dir),
    )
    model_cfg_hash = compute_patchcore_config_hash(
        backbone_name=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
        seed=seed,
        pretrained=True,
    )
    pc_cache_name = patchcore_cache_filename(
        category=category,
        seed=seed,
        backbone_name=backbone,
        coreset_sampling_ratio=coreset_ratio,
        split_hash=split_hash,
        model_cfg_hash=model_cfg_hash,
    )

    fit_paths = [
        str(_REPO_ROOT / (item if isinstance(item, str) else item["image"]))
        for item in split_data["patchcore_fit"]
    ]
    pc.fit(fit_paths, cache_name=pc_cache_name, force_recompute=False, split_hash=split_hash)
    pc_model_hash = pc.get_model_hash()

    # --- Load YOLO weights ---
    weights_path = yolo_weights_path(category, seed, weights_dir=_REPO_ROOT / "weights" / "yolo")
    model_path = str(weights_path) if weights_path.exists() else str(_REPO_ROOT / "yolov8n.pt")
    conf_thr = float(cfg["yolo"]["conf_threshold"])
    iou_thr = float(cfg["yolo"]["iou_threshold"])
    imgsz = int(cfg["yolo"].get("input_size", 416))

    yolo_model_hash = compute_yolo_model_hash(model_path, conf_thr, iou_thr, imgsz=imgsz)

    # --- Check if per-combo parquet already exists with identical hashes ---
    per_parquet = feature_table_path(category, seed, results_dir=res_dir)
    per_meta = per_parquet.with_suffix(".meta.json")
    eval_items = [dict(item, split="val") for item in split_data.get("val", [])] + [
        dict(item, split="test") for item in split_data.get("test", [])
    ]
    shift_grid = _get_shift_grid(cfg)
    expected_rows = len(eval_items) * len(shift_grid)

    if skip_existing and not force and per_parquet.exists() and per_meta.exists():
        with open(per_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if (
            meta.get("split_hash") == split_hash
            and meta.get("pc_model_hash") == pc_model_hash
            and meta.get("yolo_model_hash") == yolo_model_hash
            and int(meta.get("row_count", -1)) == expected_rows
        ):
            existing_rows = pq.read_table(str(per_parquet)).to_pylist()
            if len(existing_rows) == expected_rows:
                if not quiet:
                    print(f"[{tag}] Resumed existing feature table ({expected_rows} rows, hashes verified).")
                return existing_rows

    if not quiet:
        if weights_path.exists():
            print(f"[{tag}] YOLO weights loaded: {weights_path.name} (hash={yolo_model_hash[:8]}).")
        else:
            print(f"[{tag}] WARNING: YOLO weights not found at {weights_path}. Using base yolov8n.")

    yolo = YOLOBranch(
        model_path=model_path,
        conf_threshold=conf_thr,
        iou_threshold=iou_thr,
    )

    if not quiet:
        print(f"[{tag}] Computing normal_val calibration statistics...")
    nv_scores, nv_embeddings = _compute_normal_val_stats(pc, split_data)
    if not quiet:
        print(f"[{tag}] normal_val: {len(nv_scores)} scores, mean={np.mean(nv_scores):.4f}, std={np.std(nv_scores):.4f}")

    cache_dir = res_dir / "cache" / "feature_table" / tag
    if not quiet:
        print(f"[{tag}] Evaluating {len(eval_items)} images × {len(shift_grid)} shift combos = {expected_rows} rows.")

    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    n_cached = 0
    n_computed = 0

    for shift_name, level in shift_grid:
        for item in eval_items:
            img_path_str = str(_REPO_ROOT / item["image"])
            image_id = item["image"]

            cache_key = _row_cache_key(
                category=category,
                seed=seed,
                split_hash=split_hash,
                pc_model_hash=pc_model_hash,
                yolo_model_hash=yolo_model_hash,
                image_id=image_id,
                shift_name=shift_name,
                level=level,
            )

            if not force:
                cached = _load_row_cache(cache_dir, cache_key)
                if cached is not None:
                    rows.append(cached)
                    n_cached += 1
                    continue

            img = _load_image(img_path_str)
            if img is None:
                if not quiet:
                    print(f"  WARNING: cannot load {img_path_str}, skipping.")
                continue

            shifted = _apply_shift_safe(img, shift_name, level, seed)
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

    # Save per-(category, seed) parquet + hash manifest
    per_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(per_parquet), compression="snappy")
    with open(per_meta, "w", encoding="utf-8") as f:
        json.dump(
            {
                "category": category,
                "seed": int(seed),
                "split_hash": split_hash,
                "pc_model_hash": pc_model_hash,
                "yolo_model_hash": yolo_model_hash,
                "row_count": len(rows),
            },
            f,
            indent=2,
        )

    elapsed = time.perf_counter() - t0
    if not quiet:
        print(
            f"[{tag}] Done: {len(rows)}/{expected_rows} rows "
            f"({n_cached} cached, {n_computed} computed) in {elapsed:.1f}s -> {per_parquet.name}"
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OmniInspect-AI feature tables per (category, seed).")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Categories to include (default: dataset.eval_categories from config.yaml).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds to include (default: system.seeds from config.yaml).",
    )
    parser.add_argument("--force", action="store_true", help="Recompute all rows, ignoring caches.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip completed parquet files if hashes match.")
    parser.add_argument(
        "--output",
        default="results/feature_table.parquet",
        help="Combined output parquet file path.",
    )
    args = parser.parse_args()

    cfg = _load_config()
    categories = args.categories or cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])
    seeds = args.seeds or cfg.get("system", {}).get("seeds", [42])
    res_dir = _REPO_ROOT / cfg.get("paths", {}).get("results_dir", "results")

    all_rows: List[Dict[str, Any]] = []
    for cat in categories:
        for seed in seeds:
            print(f"\n{'='*60}")
            print(f"Category: {cat} | Seed: {seed}")
            print("=" * 60)
            rows = process_category_seed(
                cat,
                seed,
                cfg,
                force=args.force,
                skip_existing=args.skip_existing,
                results_dir=res_dir,
            )
            all_rows.extend(rows)

    if not all_rows:
        print("No rows produced. Check that splits and images exist.")
        sys.exit(1)

    out_path = _REPO_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(all_rows)
    pq.write_table(table, str(out_path), compression="snappy")

    print(f"\n{'='*70}")
    print("OmniInspect-AI Feature Table Summary")
    print("=" * 70)
    print(f"Combined Output : {out_path}")
    print(f"Total rows      : {len(all_rows)}")
    print(f"Columns         : {len(table.schema)}")
    print()

    counter = collections.Counter((r["category"], r["seed"], r["split"]) for r in all_rows)
    print(f"{'Category':<12} {'Seed':<6} {'Split':<8} {'Rows':>8}")
    print("-" * 38)
    for (cat, sd, split), cnt in sorted(counter.items()):
        print(f"{cat:<12} {sd:<6} {split:<8} {cnt:>8}")

    shift_grid_len = len(_get_shift_grid(cfg))
    splits_dir = _REPO_ROOT / cfg.get("paths", {}).get("splits_dir", "splits")
    print("\nRow-count verification:")
    all_ok = True
    for cat in categories:
        for seed in seeds:
            sp, _ = load_split_with_hash(cat, seed, splits_dir=splits_dir, verify_hash=True)
            n_eval = len(sp.get("val", [])) + len(sp.get("test", []))
            expected = n_eval * shift_grid_len
            actual = sum(1 for r in all_rows if r["category"] == cat and int(r["seed"]) == int(seed))
            status = "OK" if actual == expected else "MISMATCH"
            if status == "MISMATCH":
                all_ok = False
            print(f"  {cat}_seed{seed:<5}: expected {expected:>5}, got {actual:>5}  [{status}]")

    if not all_ok:
        sys.exit(1)
    print("\n[OK] All row counts verified.")


if __name__ == "__main__":
    main()
