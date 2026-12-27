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
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.feature_table import extract_condition_features
from src.feedback import (
    FeedbackFeatureExtractor,
    FeedbackModel,
    load_feedback_config,
    recolor_heatmap,
)
from src.fusion import ConditionAwareFuser, ConditionEstimator
from src.patchcore_branch import PatchCore
from src.preprocessing import ConditionCorrector, load_condition_correction_config
from src.triage import TriageDecision
from src.utils.artifacts import (
    compute_patchcore_config_hash,
    load_split_with_hash,
    resolve_patchcore_cache_file,
    yolo_weights_path,
)
from src.yolo_branch import YOLOBranch

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
logger = logging.getLogger(__name__)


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
    # Feature 2 optional telemetry (empty/None when condition correction is OFF)
    corrected_image: Optional[np.ndarray] = None
    applied_corrections: List[str] = field(default_factory=list)
    correction_severity: str = "nominal"
    before_conditions: Optional[Dict[str, float]] = None
    after_conditions: Optional[Dict[str, float]] = None
    correction_safety_flags: Dict[str, Any] = field(default_factory=dict)
    raw_anomaly_map: Optional[np.ndarray] = None
    # Feature 1 optional display-only telemetry (never affects scores or triage decisions)
    adapted_anomaly_heatmap_overlay: Optional[np.ndarray] = None
    adapted_anomaly_map: Optional[np.ndarray] = None
    feedback_quadrant_labels: List[int] = field(default_factory=list)
    feedback_active: bool = False


class InspectionPipeline:
    """Manages loaded models and executes real-time inspection without retraining."""

    def __init__(
        self,
        category: str = "bottle",
        seed: int = 42,
        weights_dir: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        config_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.category = category
        self.seed = int(seed)
        self.weights_dir = Path(weights_dir) if weights_dir else _REPO_ROOT / "weights" / "yolo"
        self.cache_dir = Path(cache_dir) if cache_dir else _REPO_ROOT / "results" / "cache" / "patchcore"
        self.config_path = Path(config_path) if config_path else _REPO_ROOT / "configs" / "config.yaml"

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

        # 3. Load normal_val calibration embeddings and scores for condition check
        self.normal_val_embeddings: Optional[np.ndarray] = None
        self.normal_val_scores: Optional[np.ndarray] = None
        self._load_calibration_embeddings()

        # Calibrate PatchCore score normalization strictly from normal_val scores (zero test leakage)
        if self.normal_val_scores is not None and len(self.normal_val_scores) > 0:
            self._pc_norm_baseline: float = float(np.percentile(self.normal_val_scores, 95))
            self._pc_norm_scale: float = max(0.50, float(np.std(self.normal_val_scores)) * 4.0)
        else:
            self._pc_norm_baseline = 0.12
            self._pc_norm_scale = 0.50

        # 4. Fuser, Condition Estimator, and optional Condition Corrector
        self.cond_estimator = ConditionEstimator()
        self.fuser = ConditionAwareFuser(
            base_yolo_weight=0.50,
            base_patchcore_weight=0.50,
            condition_penalty_scale=0.30,
            method="condition_aware",
        )
        corr_cfg = load_condition_correction_config(self.config_path)
        self.corrector = ConditionCorrector(config=corr_cfg)
        self.correction_enabled: bool = bool(corr_cfg.get("enabled", False))

        # 5. Feature 1: Feedback-adapted heatmap explanation (display-only; reuses PatchCore ResNet-18)
        fb_cfg = load_feedback_config(self.config_path)
        self.feedback_enabled: bool = bool(fb_cfg.get("enabled", False))
        self.feedback_grid_size: int = int(fb_cfg.get("grid_size", 4))
        self.feedback_suppress_factor: float = float(fb_cfg.get("suppress_factor", 0.0))
        self.feedback_emphasize_factor: float = float(fb_cfg.get("emphasize_factor", 1.5))
        self.feedback_model_path: str = str(fb_cfg.get("model_path", "artifacts/feedback_xgb.joblib"))
        self.feedback_store_path: str = str(fb_cfg.get("store_path", "data/feedback/feedback.parquet"))
        self.feedback_extractor = FeedbackFeatureExtractor(
            backbone=self.pc.extractor.backbone,
            grid_size=self.feedback_grid_size,
            device="cpu",
        )
        self.feedback_model: FeedbackModel = FeedbackModel.load(self.feedback_model_path)

    def reload_feedback_model(self) -> bool:
        """Reload the persisted feedback model from disk and return whether it is active."""
        self.feedback_model = FeedbackModel.load(self.feedback_model_path)
        return bool(self.feedback_model.is_active)

    def _load_calibration_embeddings(self) -> None:
        """Extract and cache normal validation embeddings for distance baseline."""
        if self.split_data is None:
            return

        normal_paths = self.split_data.get("normal_val", [])
        embeddings = []
        scores = []
        for p in normal_paths:
            full_p = _REPO_ROOT / p
            if full_p.exists():
                img = cv2.imread(str(full_p))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    pred = self.pc.predict(img_rgb)
                    embeddings.append(pred["global_embedding"])
                    scores.append(float(pred["image_score"]))

        if embeddings:
            self.normal_val_embeddings = np.array(embeddings, dtype=np.float32)
            self.normal_val_scores = np.array(scores, dtype=np.float32)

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
        enable_correction: Optional[bool] = None,
        enable_feedback: Optional[bool] = None,
    ) -> InspectionResult:
        """Execute full multimodal inspection on uint8 RGB image.

        Args:
            image: uint8 numpy array of shape (H, W, 3).
            t_low: Acceptance threshold (scores < t_low accept if optical condition nominal).
            t_high: Rejection threshold (scores >= t_high reject).
            embedding_cutoff: Maximum allowed condition embedding distance before forcing REVIEW.
            enable_correction: Optional override for `condition_correction.enabled` config flag.
            enable_feedback: Optional override for `feedback.enabled` config flag (display only).

        Returns:
            InspectionResult with all visuals, scores, decision, and rationale.
        """
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Input image must be a 3-channel RGB array.")

        H, W = image.shape[:2]
        use_correction = self.correction_enabled if enable_correction is None else bool(enable_correction)
        use_feedback = self.feedback_enabled if enable_feedback is None else bool(enable_feedback)

        # 1. Condition Features (initial measurement on original image)
        cond_before = extract_condition_features(image)
        cond_uncertainty_before = self.cond_estimator.estimate(image)

        active_image = image
        cond = dict(cond_before)
        cond_uncertainty_info = cond_uncertainty_before
        applied_corrections: List[str] = []
        correction_severity = "nominal"
        corrected_image_out: Optional[np.ndarray] = None
        before_conditions_out: Optional[Dict[str, float]] = None
        after_conditions_out: Optional[Dict[str, float]] = None
        safety_flags: Dict[str, Any] = {}
        precomputed_pc_pred: Optional[Dict[str, Any]] = None
        safety_forced_review = False
        safety_reasons: List[str] = []

        if use_correction:
            before_conditions_out = dict(cond_before)
            correction_severity = self.corrector.classify_severity(cond_before)

            if correction_severity == "severe":
                # Severe rule: do NOT attempt correction; route to REVIEW as today
                safety_forced_review = True
                safety_flags = {"severe_bypass": True, "reason": "optical_severity_severe"}
                after_conditions_out = dict(cond_before)
                logger.info(
                    "Condition correction bypassed (severity=severe): brightness=%.3f, contrast=%.3f, blur=%.2f",
                    cond_before["cond_mean_brightness"],
                    cond_before["cond_contrast"],
                    cond_before["cond_blur_laplacian_var"],
                )
            elif correction_severity in ("mild", "moderate"):
                # Pre-correction PatchCore embedding check (severe OOD cutoff & pre-vs-post safety guard)
                before_pc_pred = self.pc.predict(image, target_size=(H, W))
                before_emb_dist = self.compute_embedding_distance(
                    before_pc_pred.get("global_embedding", np.zeros(384, dtype=np.float32))
                )
                before_conditions_out["embedding_distance"] = before_emb_dist

                correction_severity = self.corrector.classify_severity(
                    cond_before,
                    embedding_distance=before_emb_dist,
                    embedding_cutoff=embedding_cutoff,
                )

                if correction_severity == "severe":
                    # Embedding distance far above tau_emb -> skip correction and route to REVIEW
                    precomputed_pc_pred = before_pc_pred
                    safety_forced_review = True
                    safety_flags = {
                        "severe_bypass": True,
                        "reason": "embedding_distance_severe",
                        "before_embedding_distance": before_emb_dist,
                    }
                    after_conditions_out = dict(before_conditions_out)
                    logger.info(
                        "Condition correction bypassed (severity=severe, emb_dist=%.4f)",
                        before_emb_dist,
                    )
                else:
                    corrected_img, applied_corrections = self.corrector.correct(image, cond_before)
                    if applied_corrections:
                        active_image = corrected_img
                        corrected_image_out = corrected_img
                        cond = extract_condition_features(active_image)
                        cond_uncertainty_info = self.cond_estimator.estimate(active_image)
                        sim_info = self.corrector.check_similarity(image, active_image)
                    else:
                        sim_info = {"ssim": 1.0, "hist_distance": 0.0, "passed": True}

                    safety_flags = {
                        "severe_bypass": False,
                        "before_embedding_distance": before_emb_dist,
                        "similarity": sim_info,
                    }
            else:
                after_conditions_out = dict(cond_before)

        # 2. YOLO Branch (runs on corrected image if correction was applied)
        yolo_pred = self.yolo.predict(active_image)
        annotated_yolo = yolo_pred.get("annotated_image", active_image.copy())
        yolo_max_conf = float(yolo_pred.get("max_confidence", 0.0))
        boxes = yolo_pred.get("boxes", [])
        classes = yolo_pred.get("classes", [])

        # 3. PatchCore Branch (runs on corrected image if correction was applied)
        if precomputed_pc_pred is not None:
            pc_pred = precomputed_pc_pred
        else:
            pc_pred = self.pc.predict(active_image, target_size=(H, W))

        raw_pc_score = float(pc_pred.get("image_score", 0.0))
        anomaly_map = pc_pred.get("anomaly_map", np.zeros((H, W), dtype=np.float32))
        global_emb = pc_pred.get("global_embedding", np.zeros(384, dtype=np.float32))

        # Create blended anomaly heatmap overlay
        norm_map = (anomaly_map - anomaly_map.min()) / max(1e-6, (anomaly_map.max() - anomaly_map.min()))
        heatmap_uint8 = (norm_map * 255.0).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay_heatmap = cv2.addWeighted(active_image, 0.55, heatmap_rgb, 0.45, 0)

        # Condition Embedding Distance
        emb_dist = self.compute_embedding_distance(global_emb)
        cond["embedding_distance"] = emb_dist

        # Evaluate post-correction safety rules if correction was applied
        if use_correction and applied_corrections:
            after_conditions_out = dict(cond)
            before_emb_dist = float(safety_flags.get("before_embedding_distance", emb_dist))
            sim_info = safety_flags.get("similarity", {"passed": True})

            still_non_nominal = not self.corrector.is_nominal(cond)
            emb_increased = emb_dist > before_emb_dist
            sim_failed = not bool(sim_info.get("passed", True))

            safety_flags.update({
                "after_embedding_distance": emb_dist,
                "still_non_nominal": still_non_nominal,
                "embedding_distance_increased": emb_increased,
                "similarity_guard_failed": sim_failed,
            })

            if still_non_nominal:
                safety_forced_review = True
                safety_reasons.append("re-measured optical conditions remain outside nominal range")
            if emb_increased:
                safety_forced_review = True
                safety_reasons.append(
                    f"PatchCore embedding distance increased after correction ({before_emb_dist:.4f} -> {emb_dist:.4f})"
                )
            if sim_failed:
                safety_forced_review = True
                safety_reasons.append(
                    f"image similarity guard triggered (SSIM={sim_info.get('ssim', 0.0):.3f}, hist_dist={sim_info.get('hist_distance', 0.0):.3f})"
                )

            logger.info(
                "Condition correction applied steps=%s | brightness: %.3f->%.3f | contrast: %.3f->%.3f | "
                "blur: %.2f->%.2f | emb_dist: %.4f->%.4f | safety_forced_review=%s",
                applied_corrections,
                before_conditions_out["cond_mean_brightness"],
                after_conditions_out["cond_mean_brightness"],
                before_conditions_out["cond_contrast"],
                after_conditions_out["cond_contrast"],
                before_conditions_out["cond_blur_laplacian_var"],
                after_conditions_out["cond_blur_laplacian_var"],
                before_emb_dist,
                emb_dist,
                safety_forced_review,
            )

        # 4. Multimodal Fusion
        # Normalize raw PatchCore anomaly score to [0, 1] relative to the calibrated normal_val baseline
        norm_pc_score = float(
            np.clip((raw_pc_score - self._pc_norm_baseline) / self._pc_norm_scale, 0.0, 1.0)
        )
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

        if safety_forced_review and use_correction:
            decision = TriageDecision.REVIEW.value
            confidence = 1.0 - abs(fused_score - 0.5) * 0.5
            if safety_flags.get("severe_bypass"):
                reason = (
                    f"Flagged for Human Review: Severe degradation bypassed automatic correction "
                    f"(brightness: {brightness:.2f}, contrast: {cond['cond_contrast']:.2f}, "
                    f"blur: {cond['cond_blur_laplacian_var']:.1f}, embedding distance: {emb_dist:.3f})."
                )
            else:
                reason = (
                    f"Flagged for Human Review (Correction Safety Guard): {'; '.join(safety_reasons)}. "
                    f"Steps tried: {', '.join(applied_corrections)}."
                )
        elif is_shifted or is_darkened or is_overexposed:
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
            corr_note = (
                f" after condition correction ({', '.join(applied_corrections)})"
                if applied_corrections
                else ""
            )
            reason = (
                f"Confirmed Normal (ACCEPT): Defect confidence ({fused_score:.3f}) is below threshold ({t_low:.2f}) "
                f"under verified nominal illumination (brightness: {brightness:.2f}){corr_note}."
            )
        else:
            decision = TriageDecision.REVIEW.value
            confidence = 1.0 - abs(fused_score - 0.5) * 2.0
            reason = (
                f"Borderline Anomaly (REVIEW): Fused score ({fused_score:.3f}) lies in ambiguity band "
                f"[{t_low:.2f}, {t_high:.2f}]. Transferred to human inspector."
            )

        # CRITICAL DISPLAY-ONLY INVARIANT (Feature 1):
        # All fused_score, branch scores, and triage decisions (ACCEPT/REJECT/REVIEW) are
        # finalized ABOVE this block. Adapted heatmaps are strictly for visual explanation
        # and MUST NEVER alter fused_score, patchcore_score, or the triage decision.
        adapted_overlay: Optional[np.ndarray] = None
        adapted_map: Optional[np.ndarray] = None
        fb_labels: List[int] = []
        fb_active = False

        if use_feedback and self.feedback_model.is_active:
            fb_feats = self.feedback_extractor.extract_image_quadrant_features(active_image, anomaly_map)
            pred_q = self.feedback_model.predict_quadrants(fb_feats)
            fb_labels = [int(v) for v in pred_q.tolist()]
            adapted_map, adapted_overlay = recolor_heatmap(
                anomaly_map=anomaly_map,
                quadrant_labels=fb_labels,
                original_image=active_image,
                grid_size=self.feedback_grid_size,
                suppress_factor=self.feedback_suppress_factor,
                emphasize_factor=self.feedback_emphasize_factor,
            )
            fb_active = True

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
            corrected_image=corrected_image_out,
            applied_corrections=applied_corrections,
            correction_severity=correction_severity,
            before_conditions=before_conditions_out,
            after_conditions=after_conditions_out,
            correction_safety_flags=safety_flags,
            raw_anomaly_map=anomaly_map,
            adapted_anomaly_heatmap_overlay=adapted_overlay,
            adapted_anomaly_map=adapted_map,
            feedback_quadrant_labels=fb_labels,
            feedback_active=fb_active,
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

