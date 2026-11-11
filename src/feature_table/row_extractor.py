"""Per-image, per-shift feature extraction for OmniInspect-AI feature table.

Each public function takes a uint8 numpy image (H, W, 3) and branch outputs,
returning a flat dict of named scalar features ready to become one parquet row.

Feature groups
--------------
condition : image quality indicators independent of branch outputs
yolo      : detector outputs (max conf, num boxes, box area, top class)
patchcore : anomaly branch outputs (z-scored score, area, kNN dist to normal)
agreement : overlap between YOLO boxes and PatchCore anomaly region
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Condition features (pure image statistics, no branch needed)
# ---------------------------------------------------------------------------

def extract_condition_features(image: np.ndarray) -> Dict[str, float]:
    """Extract illumination and optical-quality indicators from a uint8 RGB image.

    Args:
        image: uint8 numpy array of shape (H, W, 3).

    Returns:
        Dict with keys:
            cond_mean_brightness    – mean Rec.601 luminance in [0, 1]
            cond_contrast           – std-dev of luminance in [0, 1]
            cond_blur_laplacian_var – Laplacian-variance focus measure (higher = sharper)
            cond_lr_brightness_diff – left-half vs right-half mean brightness difference
            cond_tb_brightness_diff – top-half vs bottom-half mean brightness difference
    """
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Expected uint8 (H, W, 3) image.")

    img_f = image.astype(np.float32) / 255.0
    lum = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]

    h, w = lum.shape
    left = lum[:, : w // 2]
    right = lum[:, w // 2 :]
    top = lum[: h // 2, :]
    bot = lum[h // 2 :, :]

    # Laplacian-variance: standard no-reference blur estimator
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    return {
        "cond_mean_brightness": float(np.mean(lum)),
        "cond_contrast": float(np.std(lum)),
        "cond_blur_laplacian_var": lap_var,
        "cond_lr_brightness_diff": float(np.mean(left) - np.mean(right)),
        "cond_tb_brightness_diff": float(np.mean(top) - np.mean(bot)),
    }


# ---------------------------------------------------------------------------
# YOLO features
# ---------------------------------------------------------------------------

def extract_yolo_features(
    pred: Dict[str, Any],
    image_hw: Tuple[int, int],
    conf_threshold: float = 0.0,
) -> Dict[str, float]:
    """Summarise YOLO detection outputs into scalar features.

    Args:
        pred: Output of YOLOBranch.predict() — expects keys 'boxes' (N×4 xyxy),
              'classes' (N, class name strings or ints), 'confidences' (N,), 'max_confidence'.
        image_hw: (height, width) of the original image for area normalisation.
        conf_threshold: Minimum confidence to count a box.

    Returns:
        Dict with keys:
            yolo_max_conf      – highest detection confidence (0 if no detections)
            yolo_num_boxes     – number of boxes above threshold
            yolo_total_box_area – fraction of image area covered by boxes [0, 1]
            yolo_top_class     – class index of the highest-confidence detection (-1 if none)
    """
    boxes_raw = pred.get("boxes", [])
    classes_raw = pred.get("classes", [])
    confs_raw = pred.get("confidences", [])
    max_conf: float = float(pred.get("max_confidence", 0.0))

    boxes: np.ndarray = np.asarray(boxes_raw, dtype=np.float32) if len(boxes_raw) else np.empty((0, 4))
    confs: np.ndarray = np.asarray(confs_raw, dtype=np.float32) if len(confs_raw) else np.empty(0)

    # classes may be string names or ints — build a sorted unique-name → int mapping
    classes_list = list(classes_raw)
    unique_names = sorted(set(str(c) for c in classes_list))
    name_to_idx = {n: i for i, n in enumerate(unique_names)}
    classes: np.ndarray = np.array(
        [name_to_idx.get(str(c), -1) for c in classes_list], dtype=np.int32
    ) if classes_list else np.empty(0, dtype=np.int32)

    H, W = image_hw
    img_area = float(H * W) if H * W > 0 else 1.0

    if len(confs) == 0 or len(boxes) == 0:
        return {
            "yolo_max_conf": 0.0,
            "yolo_num_boxes": 0.0,
            "yolo_total_box_area": 0.0,
            "yolo_top_class": -1.0,
        }

    # Filter by threshold
    mask = confs >= conf_threshold
    filt_boxes = boxes[mask] if len(boxes) else np.empty((0, 4))
    filt_confs = confs[mask]
    filt_classes = classes[mask] if len(classes) == len(confs) else np.empty(0, dtype=np.int32)

    num_boxes = int(np.sum(mask))

    # Total box area as fraction of image
    total_area = 0.0
    for box in filt_boxes:
        x1, y1, x2, y2 = box[:4]
        bw = max(0.0, float(x2) - float(x1))
        bh = max(0.0, float(y2) - float(y1))
        total_area += bw * bh
    total_box_area_frac = float(np.clip(total_area / img_area, 0.0, 1.0))

    # Top class by highest confidence among filtered detections
    if num_boxes > 0 and len(filt_confs) > 0:
        top_idx = int(np.argmax(filt_confs))
        top_class = int(filt_classes[top_idx]) if len(filt_classes) > top_idx else -1
    else:
        top_class = -1

    return {
        "yolo_max_conf": float(max_conf),
        "yolo_num_boxes": float(num_boxes),
        "yolo_total_box_area": total_box_area_frac,
        "yolo_top_class": float(top_class),
    }


# ---------------------------------------------------------------------------
# PatchCore features
# ---------------------------------------------------------------------------

def extract_patchcore_features(
    pred: Dict[str, Any],
    normal_val_scores: np.ndarray,
    normal_val_embeddings: Optional[np.ndarray] = None,
    anomaly_threshold_percentile: float = 95.0,
) -> Dict[str, float]:
    """Summarise PatchCore outputs into scalar features.

    Args:
        pred: Output of PatchCore.predict() — expects keys 'anomaly_map',
              'image_score', 'global_embedding'.
        normal_val_scores: Array of image_score values computed on normal_val images,
                           used to z-score the current score.
        normal_val_embeddings: (N, D) array of global embeddings from normal_val images.
                               Used to compute mean kNN distance to the normal manifold.
        anomaly_threshold_percentile: Percentile of normal_val_scores used as map threshold.

    Returns:
        Dict with keys:
            pc_score_raw            – raw image_score from PatchCore
            pc_score_zscore         – z-scored image_score using normal_val statistics
            pc_map_area_above_thr   – fraction of anomaly map pixels above threshold [0, 1]
            pc_knn_dist_to_normal   – mean distance of global_embedding to k=5 normal embeddings
    """
    image_score = float(pred.get("image_score", 0.0))
    anomaly_map: np.ndarray = np.asarray(pred.get("anomaly_map", np.zeros((224, 224))), dtype=np.float32)
    global_emb: np.ndarray = np.asarray(pred.get("global_embedding", np.zeros(384)), dtype=np.float32)

    # Z-score using normal_val statistics
    mu = float(np.mean(normal_val_scores)) if len(normal_val_scores) > 0 else 0.0
    sigma = float(np.std(normal_val_scores)) if len(normal_val_scores) > 1 else 1.0
    sigma = sigma if sigma > 1e-8 else 1.0
    pc_score_zscore = (image_score - mu) / sigma

    # Anomaly map area above threshold (percentile of normal_val_scores on the map scale)
    if len(normal_val_scores) > 0:
        map_thr = float(np.percentile(normal_val_scores, anomaly_threshold_percentile))
    else:
        map_thr = float(np.percentile(anomaly_map, anomaly_threshold_percentile))
    map_area = float(np.mean(anomaly_map > map_thr))

    # kNN distance from global_embedding to normal_val embeddings
    if normal_val_embeddings is not None and len(normal_val_embeddings) > 0:
        emb_norm = normal_val_embeddings.astype(np.float32)
        diffs = emb_norm - global_emb[np.newaxis, :]  # (N, D)
        dists = np.linalg.norm(diffs, axis=1)         # (N,)
        k = min(5, len(dists))
        knn_dist = float(np.mean(np.partition(dists, k - 1)[:k]))
    else:
        knn_dist = float("nan")

    return {
        "pc_score_raw": image_score,
        "pc_score_zscore": float(pc_score_zscore),
        "pc_map_area_above_thr": map_area,
        "pc_knn_dist_to_normal": knn_dist,
    }


# ---------------------------------------------------------------------------
# Agreement features
# ---------------------------------------------------------------------------

def extract_agreement_features(
    yolo_pred: Dict[str, Any],
    pc_pred: Dict[str, Any],
    image_hw: Tuple[int, int],
    anomaly_threshold_percentile: float = 95.0,
    normal_val_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute spatial agreement between YOLO boxes and PatchCore anomaly map.

    The anomaly map is binarised at the 95th-percentile of normal_val_scores (or
    its own distribution if no reference is available), then intersected with the
    union of YOLO bounding boxes.

    Args:
        yolo_pred: Output of YOLOBranch.predict().
        pc_pred: Output of PatchCore.predict().
        image_hw: (height, width) of the original image.
        anomaly_threshold_percentile: Percentile for binary map threshold.
        normal_val_scores: image_score values on normal_val images for calibration.

    Returns:
        Dict with keys:
            agree_iou           – IoU between YOLO box union and binary anomaly region
            agree_yolo_in_map   – fraction of YOLO box pixels that are anomalous
            agree_map_in_yolo   – fraction of anomaly map pixels inside YOLO boxes
    """
    H, W = image_hw
    anomaly_map: np.ndarray = np.asarray(
        pc_pred.get("anomaly_map", np.zeros((H, W))), dtype=np.float32
    )

    # Resize anomaly map to image dimensions if needed
    if anomaly_map.shape != (H, W):
        anomaly_map = cv2.resize(anomaly_map, (W, H), interpolation=cv2.INTER_LINEAR)

    # Binarise anomaly map
    if normal_val_scores is not None and len(normal_val_scores) > 0:
        thr = float(np.percentile(normal_val_scores, anomaly_threshold_percentile))
    else:
        thr = float(np.percentile(anomaly_map, anomaly_threshold_percentile))
    binary_map = (anomaly_map > thr).astype(np.uint8)

    # Build YOLO box mask
    boxes: np.ndarray = np.asarray(yolo_pred.get("boxes", []))
    box_mask = np.zeros((H, W), dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 > x1 and y2 > y1:
            box_mask[y1:y2, x1:x2] = 1

    # Intersection / Union
    intersection = int(np.sum(binary_map & box_mask))
    union = int(np.sum(binary_map | box_mask))
    iou = float(intersection / union) if union > 0 else 0.0

    # Fraction of YOLO box pixels that are anomalous
    box_pixels = int(np.sum(box_mask))
    yolo_in_map = float(intersection / box_pixels) if box_pixels > 0 else 0.0

    # Fraction of anomaly pixels inside YOLO boxes
    map_pixels = int(np.sum(binary_map))
    map_in_yolo = float(intersection / map_pixels) if map_pixels > 0 else 0.0

    return {
        "agree_iou": iou,
        "agree_yolo_in_map": yolo_in_map,
        "agree_map_in_yolo": map_in_yolo,
    }


# ---------------------------------------------------------------------------
# Full row assembly
# ---------------------------------------------------------------------------

def build_row(
    *,
    image_id: str,
    split: str,
    category: str,
    seed: int,
    label: str,
    defect_type: str,
    novelty: str,
    shift_name: str,
    shift_level: int,
    image: np.ndarray,
    yolo_pred: Dict[str, Any],
    pc_pred: Dict[str, Any],
    normal_val_scores: np.ndarray,
    normal_val_embeddings: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Assemble one flat parquet row from metadata and branch predictions.

    Args:
        image_id: Unique image identifier (relative path string).
        split: 'val' or 'test'.
        category: MVTec category name.
        seed: Global random seed used for splits.
        label: 'good' or 'defective'.
        defect_type: Defect category string ('good' for normal images).
        novelty: 'known', 'unknown', or 'good'.
        shift_name: Name of the shift function (e.g. 'brightness').
        shift_level: Severity level integer (0 = clean).
        image: Shifted uint8 (H, W, 3) image.
        yolo_pred: Output of YOLOBranch.predict().
        pc_pred: Output of PatchCore.predict().
        normal_val_scores: Array of image_score values from normal_val images.
        normal_val_embeddings: (N, D) array of global embeddings from normal_val images.

    Returns:
        Flat dict with all metadata and feature columns.
    """
    H, W = image.shape[:2]

    cond = extract_condition_features(image)
    yolo = extract_yolo_features(yolo_pred, (H, W))
    pc = extract_patchcore_features(pc_pred, normal_val_scores, normal_val_embeddings)
    agree = extract_agreement_features(
        yolo_pred, pc_pred, (H, W), normal_val_scores=normal_val_scores
    )

    return {
        # --- Metadata ---
        "image_id": image_id,
        "split": split,
        "category": category,
        "seed": seed,
        "label": label,
        "defect_type": defect_type,
        "novelty": novelty,
        "shift_name": shift_name,
        "shift_level": shift_level,
        # --- Condition features ---
        **cond,
        # --- YOLO features ---
        **yolo,
        # --- PatchCore features ---
        **pc,
        # --- Agreement features ---
        **agree,
    }
