"""Inspection pipeline and condition-aware triage engine for OmniInspect-AI Streamlit App.

Loads pre-trained YOLO and pre-fitted PatchCore models from disk caches (no retraining).
Runs:
1. YOLO known-defect detection
2. PatchCore anomaly heatmap & scoring
3. Environmental condition indicators (luminance, contrast, focus blur, embedding distance)
4. Multimodal condition-aware fusion
5. 3-way triage (ACCEPT / REJECT / REVIEW) with plain-language rationale
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.feature_table import extract_condition_features
from src.fusion import ConditionAwareFuser, ConditionEstimator
from src.patchcore_branch import PatchCore
from src.triage import TriageDecision
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    load_split_with_hash,
    resolve_patchcore_cache_file,
    yolo_weights_path,
)
from src.yolo_branch import YOLOBranch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class InspectionResult:
    """Complete multimodal inspection output."""
    decision: str  # 'ACCEPT', 'REJECT', or 'REVIEW'
    confidence: float  # [0.0, 1.0]
    reason: str  # Plain-language explanation of the triage decision
    fused_score: float  # Combined defect score [0.0, 1.0]
    yolo_score: float  # Max YOLO detection confidence
    patchcore_score: float  # Raw PatchCore image anomaly score
    condition_indicators: Dict[str, float]  # Luminance, contrast, blur, embedding distance
    annotated_yolo_image: np.ndarray  # RGB image with bounding boxes
    anomaly_heatmap_overlay: np.ndarray  # RGB image with blended anomaly heatmap
    yolo_boxes: List[List[float]] = field(default_factory=list)
    yolo_classes: List[str] = field(default_factory=list)


class InspectionPipeline:
    """Manages loaded models and executes real-time inspection without retraining."""

    def __init__(
        self,
        category: str = "bottle",
        seed: int = 42,
        weights_dir: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.category = category
        self.seed = int(seed)
        self.weights_dir = Path(weights_dir) if weights_dir else _REPO_ROOT / "weights" / "yolo"
        self.cache_dir = Path(cache_dir) if cache_dir else _REPO_ROOT / "results" / "cache" / "patchcore"

        # Load split with integrity verification
        self.split_data: Optional[Dict[str, Any]] = None
        self.split_hash: str = ""
        try:
            self.split_data, self.split_hash = load_split_with_hash(
                category=self.category,
                seed=self.seed,
                splits_dir=_REPO_ROOT / "splits",
                verify_hash=True,
            )
        except FileNotFoundError:
            self.split_data = None

        # 1. Load YOLO branch from seeded weights
        yolo_path = yolo_weights_path(self.category, self.seed, weights_dir=self.weights_dir)
        if not yolo_path.exists():
            yolo_path = _REPO_ROOT / "yolov8n.pt"

        self.yolo = YOLOBranch(
            model_path=str(yolo_path),
            conf_threshold=0.25,
            iou_threshold=0.45,
            device="cpu",
        )

        # 2. Load PatchCore branch from hash-verified disk cache
        self.pc = PatchCore(
            backbone_name="resnet18",
            cache_dir=str(self.cache_dir),
            seed=self.seed,
            device="cpu",
        )
        cfg_hash = compute_patchcore_config_hash(
            backbone_name="resnet18",
            layers=["layer2", "layer3"],
            coreset_sampling_ratio=0.10,
            num_neighbors=3,
            seed=self.seed,
            pretrained=True,
        )
        pc_cache_file = resolve_patchcore_cache_file(
            category=self.category,
            seed=self.seed,
            backbone_name="resnet18",
            coreset_sampling_ratio=0.10,
            split_hash=self.split_hash,
            model_cfg_hash=cfg_hash,
            cache_dir=self.cache_dir,
        )
        if pc_cache_file.exists():
            loaded = self.pc.load_memory_bank(
                pc_cache_file,
                expected_split_hash=self.split_hash or None,
                expected_model_config_hash=cfg_hash,
            )
            if not loaded:
                raise ValueError(f"PatchCore cache failed split/model hash verification: {pc_cache_file}")
        else:
            raise FileNotFoundError(f"PatchCore cache file not found: {pc_cache_file}")

        # 3. Load normal_val calibration embeddings for condition embedding-distance check
        self.normal_val_embeddings: Optional[np.ndarray] = None
        self._load_calibration_embeddings()

        # 4. Fuser and Condition Estimator
        self.cond_estimator = ConditionEstimator()
        self.fuser = ConditionAwareFuser(
            base_yolo_weight=0.50,
            base_patchcore_weight=0.50,
            condition_penalty_scale=0.30,
            method="condition_aware",
        )

    def _load_calibration_embeddings(self) -> None:
        """Extract and cache normal validation embeddings for distance baseline."""
        if self.split_data is None:
            return

        normal_paths = self.split_data.get("normal_val", [])
        embeddings = []
        for p in normal_paths:
            full_p = _REPO_ROOT / p
            if full_p.exists():
                img = cv2.imread(str(full_p))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    pred = self.pc.predict(img_rgb)
                    embeddings.append(pred["global_embedding"])

        if embeddings:
            self.normal_val_embeddings = np.array(embeddings, dtype=np.float32)

    def compute_embedding_distance(self, test_embedding: np.ndarray) -> float:
        """Compute mean distance of global embedding to k=3 normal embeddings."""
        if self.normal_val_embeddings is None or len(self.normal_val_embeddings) == 0:
            return 0.0

        diffs = self.normal_val_embeddings - test_embedding[np.newaxis, :]
        dists = np.linalg.norm(diffs, axis=1)
        k = min(3, len(dists))
        return float(np.mean(np.partition(dists, k - 1)[:k]))

    def inspect(
        self,
        image: np.ndarray,
        t_low: float = 0.50,
        t_high: float = 0.75,
        embedding_cutoff: float = 0.25,
    ) -> InspectionResult:
        """Execute full multimodal inspection on uint8 RGB image.

        Args:
            image: uint8 numpy array of shape (H, W, 3).
            t_low: Acceptance threshold (scores < t_low accept if optical condition nominal).
            t_high: Rejection threshold (scores >= t_high reject).
            embedding_cutoff: Maximum allowed condition embedding distance before forcing REVIEW.

        Returns:
            InspectionResult with all visuals, scores, decision, and rationale.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Input image must be a 3-channel RGB array.")

        H, W = image.shape[:2]

        # 1. Condition Features
        cond = extract_condition_features(image)
        cond_uncertainty_info = self.cond_estimator.estimate(image)

        # 2. YOLO Branch
        yolo_pred = self.yolo.predict(image)
        annotated_yolo = yolo_pred.get("annotated_image", image.copy())
        yolo_max_conf = float(yolo_pred.get("max_confidence", 0.0))
        boxes = yolo_pred.get("boxes", [])
        classes = yolo_pred.get("classes", [])

        # 3. PatchCore Branch
        pc_pred = self.pc.predict(image, target_size=(H, W))
        raw_pc_score = float(pc_pred.get("image_score", 0.0))
        anomaly_map = pc_pred.get("anomaly_map", np.zeros((H, W), dtype=np.float32))
        global_emb = pc_pred.get("global_embedding", np.zeros(384, dtype=np.float32))

        # Create blended anomaly heatmap overlay
        norm_map = (anomaly_map - anomaly_map.min()) / max(1e-6, (anomaly_map.max() - anomaly_map.min()))
        heatmap_uint8 = (norm_map * 255.0).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay_heatmap = cv2.addWeighted(image, 0.55, heatmap_rgb, 0.45, 0)

        # Condition Embedding Distance
        emb_dist = self.compute_embedding_distance(global_emb)
        cond["embedding_distance"] = emb_dist

        # 4. Multimodal Fusion
        # Normalize raw patchcore score to ~[0, 1] for fusion
        # (clean normal is ~0.13, defects are ~0.3 - 2.0)
        norm_pc_score = float(np.clip((raw_pc_score - 0.12) / 0.50, 0.0, 1.0))
        fused_dict = self.fuser.fuse(
            yolo_score=yolo_max_conf,
            patchcore_score=norm_pc_score,
            condition_metrics=cond_uncertainty_info,
        )
        fused_score = float(fused_dict["fused_score"])

        # 5. Triage Decision & Rationale
        brightness = cond["cond_mean_brightness"]
        is_darkened = brightness < 0.25
        is_overexposed = brightness > 0.85
        is_shifted = emb_dist > embedding_cutoff

        if is_shifted or is_darkened or is_overexposed:
            decision = TriageDecision.REVIEW.value
            confidence = 1.0 - abs(fused_score - 0.5) * 0.5
            if is_darkened:
                reason = (
                    f"Flagged for Human Review: Severe under-illumination / darkening detected "
                    f"(mean brightness: {brightness:.2f} < 0.25, embedding distance: {emb_dist:.3f} > {embedding_cutoff:.3f}). "
                    f"Routed to manual queue to protect inspection integrity."
                )
            elif is_overexposed:
                reason = (
                    f"Flagged for Human Review: High optical glare / over-exposure detected "
                    f"(mean brightness: {brightness:.2f} > 0.85). Manual verification required."
                )
            else:
                reason = (
                    f"Flagged for Human Review: Environmental condition shift detected "
                    f"(embedding manifold distance {emb_dist:.3f} exceeds threshold {embedding_cutoff:.3f})."
                )
        elif fused_score >= t_high:
            decision = TriageDecision.REJECT.value
            confidence = float(np.clip(fused_score, 0.0, 1.0))
            if len(boxes) > 0:
                top_cls = classes[0] if classes else "defect"
                reason = (
                    f"Confirmed Defect (REJECT): YOLO detected '{top_cls}' with {yolo_max_conf*100:.1f}% confidence; "
                    f"PatchCore anomaly score ({raw_pc_score:.3f}) confirms surface distortion."
                )
            else:
                reason = (
                    f"Confirmed Defect (REJECT): PatchCore anomaly score ({raw_pc_score:.3f}) exceeds threshold. "
                    f"Novel/unknown defect detected."
                )
        elif fused_score <= t_low:
            decision = TriageDecision.ACCEPT.value
            confidence = float(np.clip(1.0 - fused_score, 0.0, 1.0))
            reason = (
                f"Confirmed Normal (ACCEPT): Defect confidence ({fused_score:.3f}) is below threshold ({t_low:.2f}) "
                f"under verified nominal illumination (brightness: {brightness:.2f})."
            )
        else:
            decision = TriageDecision.REVIEW.value
            confidence = 1.0 - abs(fused_score - 0.5) * 2.0
            reason = (
                f"Borderline Anomaly (REVIEW): Fused score ({fused_score:.3f}) lies in ambiguity band "
                f"[{t_low:.2f}, {t_high:.2f}]. Transferred to human inspector."
            )

        return InspectionResult(
            decision=decision,
            confidence=confidence,
            reason=reason,
            fused_score=fused_score,
            yolo_score=yolo_max_conf,
            patchcore_score=raw_pc_score,
            condition_indicators=cond,
            annotated_yolo_image=annotated_yolo,
            anomaly_heatmap_overlay=overlay_heatmap,
            yolo_boxes=boxes,
            yolo_classes=classes,
        )


def update_rolling_decision_history(
    history: List[str],
    new_decision: str,
    window_size: int = 10,
    alert_threshold: float = 0.20,
) -> Tuple[List[str], float, bool]:
    """Maintain rolling window of last N inspection decisions and trigger defect-rate alert.

    Args:
        history: Current list of decision strings ('ACCEPT', 'REJECT', 'REVIEW').
        new_decision: Latest inspection decision.
        window_size: Number of recent decisions to consider (N).
        alert_threshold: Fraction of defects (REJECT) triggering an alert (e.g. 0.20 = 20%).

    Returns:
        Tuple of:
            - updated_history (trimmed to window_size)
            - rolling_defect_rate (fraction of REJECT in window)
            - alert_triggered (bool: True if defect rate exceeds alert_threshold)
    """
    updated = list(history) + [new_decision]
    if len(updated) > window_size:
        updated = updated[-window_size:]

    n_items = len(updated)
    if n_items == 0:
        return updated, 0.0, False

    # Defect items are REJECT
    reject_count = sum(1 for d in updated if d == "REJECT")
    defect_rate = float(reject_count / n_items)
    alert_triggered = bool(defect_rate > alert_threshold)

    return updated, defect_rate, alert_triggered

