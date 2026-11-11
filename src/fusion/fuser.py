"""Condition-Aware Multimodal Fusion for OmniInspect-AI.

Fuses YOLO known-defect detection scores and PatchCore anomaly scores
with dynamic weighting based on environmental illumination indicators.
"""

from typing import Dict, Any, Optional
import numpy as np


class ConditionAwareFuser:
    """Fuses known-defect detector and anomaly branch scores conditioned on lighting quality."""

    def __init__(
        self,
        base_yolo_weight: float = 0.50,
        base_patchcore_weight: float = 0.50,
        condition_penalty_scale: float = 0.30,
        method: str = "condition_aware",
    ) -> None:
        """Initialize ConditionAwareFuser.

        Args:
            base_yolo_weight: Base weight assigned to YOLO branch.
            base_patchcore_weight: Base weight assigned to PatchCore branch.
            condition_penalty_scale: Sensitivity factor attenuating anomaly score
                                     under severe optical distortion / shift.
            method: Fusion strategy ('condition_aware', 'linear', or 'max').
        """
        self.base_yolo_weight = float(base_yolo_weight)
        self.base_patchcore_weight = float(base_patchcore_weight)
        self.condition_penalty_scale = float(condition_penalty_scale)
        self.method = method

    def fuse(
        self,
        yolo_score: float,
        patchcore_score: float,
        condition_metrics: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compute fused defect confidence score.

        Args:
            yolo_score: Known defect confidence in [0, 1].
            patchcore_score: PatchCore anomaly score in [0, 1].
            condition_metrics: Output from ConditionEstimator, containing
                               'condition_uncertainty' and luminance statistics.

        Returns:
            Dictionary containing:
                - 'fused_score': Combined defect score in [0, 1].
                - 'effective_yolo_weight': Normalized weight applied to YOLO.
                - 'effective_patchcore_weight': Normalized weight applied to PatchCore.
                - 'condition_uncertainty': Assessed condition uncertainty.
        """
        y_score = float(np.clip(yolo_score, 0.0, 1.0))
        pc_score = float(np.clip(patchcore_score, 0.0, 1.0))

        cond = condition_metrics or {}
        uncertainty = float(cond.get("condition_uncertainty", 0.0))

        if self.method == "max":
            fused = max(y_score, pc_score)
            return {
                "fused_score": fused,
                "effective_yolo_weight": 0.5,
                "effective_patchcore_weight": 0.5,
                "condition_uncertainty": uncertainty,
            }

        if self.method == "linear":
            w_sum = self.base_yolo_weight + self.base_patchcore_weight
            wy = self.base_yolo_weight / w_sum
            wp = self.base_patchcore_weight / w_sum
            fused = wy * y_score + wp * pc_score
            return {
                "fused_score": float(np.clip(fused, 0.0, 1.0)),
                "effective_yolo_weight": wy,
                "effective_patchcore_weight": wp,
                "condition_uncertainty": uncertainty,
            }

        # Method: "condition_aware"
        # Under extreme illumination shifts, PatchCore feature drift increases false alarm risk.
        # We attenuate the anomaly branch weight proportionally to condition uncertainty.
        penalty = self.condition_penalty_scale * uncertainty
        adj_pc_w = max(0.05, self.base_patchcore_weight * (1.0 - penalty))
        adj_y_w = self.base_yolo_weight

        total_w = adj_y_w + adj_pc_w
        norm_y_w = adj_y_w / total_w
        norm_pc_w = adj_pc_w / total_w

        fused = norm_y_w * y_score + norm_pc_w * pc_score

        # If YOLO strongly detected a known defect, preserve high defect confidence
        if y_score > 0.8:
            fused = max(fused, y_score)

        return {
            "fused_score": float(np.clip(fused, 0.0, 1.0)),
            "effective_yolo_weight": norm_y_w,
            "effective_patchcore_weight": norm_pc_w,
            "condition_uncertainty": uncertainty,
        }

