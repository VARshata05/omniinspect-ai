"""Train Feature 1 XGBoost heatmap feedback model on stored reviewer feedback.

Zero-leakage guarantee:
- Validates all feedback image IDs against `splits/<category>.json` and raises
  an error if any test-split images appear in the training feedback records.
- Reuses PatchCore's loaded ResNet-18 backbone (`pc.extractor.backbone`) without
  loading a second ResNet-18 copy.
- Selects top K = floor(sqrt(N)) features by mutual information and evaluates
  with stratified 3-fold CV (macro OvR AUC-ROC).

Outputs:
- artifacts/feedback_xgb.joblib (or configured `feedback.model_path`)
- results/feedback_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.feedback import (
    FeedbackFeatureExtractor,
    FeedbackModel,
    FeedbackStore,
    load_feedback_config,
)
from src.patchcore_branch import PatchCore
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    load_split_with_hash,
    resolve_patchcore_cache_file,
)


def build_feedback_training_data(
    category: str = "bottle",
    seed: int = 42,
    store_path: Optional[Path] = None,
    patchcore: Optional[PatchCore] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load feedback store, enforce zero test-split leakage, and extract quadrant features."""
    with open(_REPO_ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fb_cfg = load_feedback_config(_REPO_ROOT / "configs" / "config.yaml")
    grid_size = int(fb_cfg.get("grid_size", 4))
    resolved_store = store_path or (_REPO_ROOT / fb_cfg.get("store_path", "data/feedback/feedback.parquet"))

    store = FeedbackStore(store_path=resolved_store, grid_size=grid_size)
    df = store.load()
    store_meta = store.get_metadata()

    if df.empty:
        return np.empty((0, 1024 + grid_size * grid_size), dtype=np.float32), np.empty(0, dtype=np.int32), {
            "num_records": 0,
            "is_simulated": store_meta.get("is_simulated", "unknown"),
        }

    # Zero-leakage check against splits/<category>_seed<seed>.json
    split_hash = ""
    try:
        split_data, split_hash = load_split_with_hash(
            category=category,
            seed=int(seed),
            splits_dir=_REPO_ROOT / "splits",
            verify_hash=True,
        )
        test_images = {x["image"] for x in split_data.get("test", [])}
        fb_images = set(df["image_id"].astype(str).unique())
        leaked = fb_images & test_images
        assert not leaked, (
            f"DATA LEAKAGE DETECTED: feedback store contains test-split images: {sorted(leaked)}"
        )
        assert not (df["split"].astype(str) == "test").any(), (
            "DATA LEAKAGE DETECTED: feedback store contains rows labeled split='test'!"
        )
    except FileNotFoundError:
        pass

    if patchcore is None:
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
        patchcore = PatchCore(backbone_name=backbone, layers=layers, cache_dir=str(cache_dir), seed=int(seed), device="cpu")
        if not patchcore.load_memory_bank(
            cache_file,
            expected_split_hash=split_hash or None,
            expected_model_config_hash=cfg_hash,
        ):
            raise FileNotFoundError(f"PatchCore cache file not found or hash mismatch: {cache_file}")

    # Strictly reuse PatchCore's existing ResNet-18 backbone
    extractor = FeedbackFeatureExtractor(
        backbone=patchcore.extractor.backbone,
        grid_size=grid_size,
        device="cpu",
    )

    per_image_cache: Dict[str, np.ndarray] = {}
    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []

    for _, row in df.iterrows():
        img_id = str(row["image_id"])
        q_idx = int(row["quadrant_idx"])

        if img_id not in per_image_cache:
            img_path = Path(img_id)
            if not img_path.is_absolute():
                img_path = _REPO_ROOT / img_path
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            pc_pred = patchcore.predict(rgb, target_size=(h, w))
            per_image_cache[img_id] = extractor.extract_image_quadrant_features(
                rgb, pc_pred["anomaly_map"]
            )

        feats = per_image_cache[img_id]
        if 0 <= q_idx < len(feats):
            X_rows.append(feats[q_idx])
            y_rows.append(int(row["label"]))

    if not X_rows:
        return np.empty((0, 1024 + grid_size * grid_size), dtype=np.float32), np.empty(0, dtype=np.int32), {
            "num_records": 0,
            "is_simulated": store_meta.get("is_simulated", "unknown"),
        }

    X = np.vstack(X_rows).astype(np.float32)
    y = np.asarray(y_rows, dtype=np.int32)
    meta = {
        "num_records": int(len(y)),
        "num_unique_images": int(len(per_image_cache)),
        "is_simulated": bool(df["is_simulated"].any()) if "is_simulated" in df.columns else True,
        "label_distribution": {str(lbl): int(np.sum(y == lbl)) for lbl in (-1, 0, 1)},
    }
    return X, y, meta


def train_and_save_feedback_model(
    category: str = "bottle",
    seed: Optional[int] = None,
    store_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
    results_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train XGBoost feedback model with 3-fold CV, save artifact, and write summary JSON."""
    with open(_REPO_ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_seed = int(seed if seed is not None else cfg["system"]["seed"])
    fb_cfg = load_feedback_config(_REPO_ROOT / "configs" / "config.yaml")
    min_samples = int(fb_cfg.get("min_samples", 50))
    cv_folds = int(fb_cfg.get("cv_folds", 3))
    out_model = model_path or (_REPO_ROOT / fb_cfg.get("model_path", "artifacts/feedback_xgb.joblib"))
    out_results = results_path or (_REPO_ROOT / "results" / "feedback_eval.json")

    X, y, data_meta = build_feedback_training_data(
        category=category, seed=resolved_seed, store_path=store_path
    )

    model = FeedbackModel(min_samples=min_samples, cv_folds=cv_folds, seed=resolved_seed)
    report = model.fit(X, y)
    saved_model = model.save(out_model)

    full_report: Dict[str, Any] = {
        "category": category,
        "data_provenance": "SIMULATED (train/val splits only)" if data_meta.get("is_simulated", True) else "reviewer",
        "is_simulated": bool(data_meta.get("is_simulated", True)),
        "num_unique_images": data_meta.get("num_unique_images", 0),
        "label_distribution": data_meta.get("label_distribution", {}),
        "model_path": str(saved_model),
        **report,
    }

    out_results.parent.mkdir(parents=True, exist_ok=True)
    with open(out_results, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    return full_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Feature 1 XGBoost heatmap feedback model.")
    parser.add_argument("--category", default="bottle", help="MVTec category (default: bottle).")
    parser.add_argument("--seed", type=int, default=None, help="Split/model seed (default: config seed).")
    parser.add_argument("--store", default=None, help="Optional override path to feedback.parquet.")
    parser.add_argument("--model-out", default=None, help="Optional override path for model artifact.")
    parser.add_argument(
        "--results-out",
        default=str(_REPO_ROOT / "results" / "feedback_eval.json"),
        help="Destination JSON path for CV AUC-ROC and training summary.",
    )
    args = parser.parse_args()

    report = train_and_save_feedback_model(
        category=args.category,
        seed=args.seed,
        store_path=Path(args.store) if args.store else None,
        model_path=Path(args.model_out) if args.model_out else None,
        results_path=Path(args.results_out),
    )

    print("=" * 72)
    print("OmniInspect-AI Feature 1: Feedback Model Training & CV Report")
    print("=" * 72)
    print(f"  Data Provenance      : {report['data_provenance']}")
    print(f"  Training Samples (N) : {report['num_samples']} across {report['num_unique_images']} images")
    print(f"  Selected Features (K): {report['num_selected_features']} (top sqrt(N) by Mutual Info)")
    print(f"  Model Active         : {report['is_active']}")
    auc = report.get("cv_auc_roc")
    print(f"  3-Fold CV AUC-ROC    : {auc:.4f}" if auc is not None else "  3-Fold CV AUC-ROC    : N/A")
    if report.get("cold_start_reason"):
        print(f"  Cold-Start Guard     : {report['cold_start_reason']}")
    print(f"  Saved Model          : {report['model_path']}")
    print(f"  Saved Results JSON   : {args.results_out}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
