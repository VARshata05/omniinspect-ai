"""Fusion baselines and learned fusion methods for OmniInspect-AI.

Implements 8 multimodal fusion strategies on the feature table:
1. YOLO-only (highest detection confidence)
2. PatchCore-only (threshold at 95th percentile of clean normal_val scores)
3. OR rule (positive if YOLO or PatchCore exceeds calibrated threshold)
4. Max of z-scored scores (z-score both branches on clean val, then max)
5. Average of z-scored scores (mean of branch z-scores)
6. Logistic regression on branch features only
7. Logistic regression on branch plus condition features
8. HistGradientBoosting on branch plus condition features

Strict zero-leakage protocol:
- All models fit ONLY on validation rows (split == 'val').
- All operating points calibrate ONLY on clean validation rows (split == 'val' & shift_level == 0).
- Evaluation runs ONLY on test rows (split == 'test').
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BRANCH_FEATURES: List[str] = [
    "yolo_max_conf",
    "yolo_num_boxes",
    "yolo_total_box_area",
    "pc_score_raw",
    "pc_score_zscore",
    "pc_map_area_above_thr",
    "agree_iou",
]

CONDITION_FEATURES: List[str] = [
    "cond_mean_brightness",
    "cond_contrast",
    "cond_blur_laplacian_var",
    "cond_lr_brightness_diff",
    "cond_tb_brightness_diff",
]

ALL_FEATURES: List[str] = BRANCH_FEATURES + CONDITION_FEATURES


def _find_best_f1_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    candidates: Optional[np.ndarray] = None,
    default_tau: float = 0.50,
) -> float:
    """Find operating threshold maximizing F1 score on validation set."""
    if len(y_true) == 0 or len(scores) == 0:
        return default_tau

    if candidates is None:
        unique_vals = np.unique(scores)
        if len(unique_vals) > 50:
            candidates = np.percentile(scores, np.linspace(1, 99, 50))
        else:
            candidates = unique_vals

    best_f1 = -1.0
    best_tau = default_tau

    for tau in candidates:
        preds = (scores >= tau).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return best_tau


class BaseFusionMethod(ABC):
    """Abstract base class for multimodal fusion strategies."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.operating_threshold: float = 0.50
        self.is_fitted: bool = False

    @abstractmethod
    def fit(self, val_df: pd.DataFrame) -> "BaseFusionMethod":
        """Fit any trainable parameters on validation rows only."""
        pass

    @abstractmethod
    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        """Calibrate operating threshold on clean validation rows only."""
        pass

    @abstractmethod
    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Compute continuous defect score for ranking / AUROC."""
        pass

    def predict_binary(self, df: pd.DataFrame) -> np.ndarray:
        """Compute binary defect classification at operating point."""
        scores = self.predict_score(df)
        return (scores >= self.operating_threshold).astype(int)

    def evaluate(self, df: pd.DataFrame) -> Dict[str, float]:
        """Compute AUROC, F1, precision, recall at the calibrated operating point.

        Args:
            df: DataFrame containing evaluation samples with 'label' column.

        Returns:
            Dictionary with keys: 'auroc', 'f1', 'precision', 'recall', 'threshold'.
        """
        y_true = (df["label"] == "defective").astype(int).values
        scores = self.predict_score(df)
        preds = (scores >= self.operating_threshold).astype(int)

        if len(set(y_true)) > 1:
            auroc = float(roc_auc_score(y_true, scores))
        else:
            auroc = 1.0

        f1 = float(f1_score(y_true, preds, zero_division=0))
        precision = float(precision_score(y_true, preds, zero_division=0))
        recall = float(recall_score(y_true, preds, zero_division=0))

        return {
            "auroc": auroc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "threshold": self.operating_threshold,
        }


# ---------------------------------------------------------------------------
# 1. YOLO-Only Baseline
# ---------------------------------------------------------------------------

class YOLOOnlyFusion(BaseFusionMethod):
    """YOLO detector baseline using maximum box confidence score."""

    def __init__(self, default_tau: float = 0.25) -> None:
        super().__init__("yolo_only")
        self.operating_threshold = default_tau

    def fit(self, val_df: pd.DataFrame) -> "YOLOOnlyFusion":
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        y_true = (clean_val_df["label"] == "defective").astype(int).values
        scores = clean_val_df["yolo_max_conf"].values
        self.operating_threshold = _find_best_f1_threshold(
            y_true, scores, default_tau=0.25
        )
        # Rule: YOLO threshold must never be below the detector's confidence
        # threshold (0.25).  YOLO cannot produce detections with conf < 0.25,
        # so any threshold below that is meaningless and would flag every image.
        self.operating_threshold = max(self.operating_threshold, 0.25)
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(df["yolo_max_conf"].values, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. PatchCore-Only Baseline
# ---------------------------------------------------------------------------

class PatchCoreOnlyFusion(BaseFusionMethod):
    """PatchCore anomaly baseline thresholded at 95th percentile of clean normal_val scores."""

    def __init__(self) -> None:
        super().__init__("patchcore_only")

    def fit(self, val_df: pd.DataFrame) -> "PatchCoreOnlyFusion":
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        # Prompt requirement: threshold at 95th percentile of clean normal_val scores
        good_mask = clean_val_df["label"] == "good"
        good_scores = clean_val_df.loc[good_mask, "pc_score_raw"].values
        if len(good_scores) > 0:
            self.operating_threshold = float(np.percentile(good_scores, 95.0))
        else:
            self.operating_threshold = float(clean_val_df["pc_score_raw"].median())
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(df["pc_score_raw"].values, dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. OR Rule Fusion
# ---------------------------------------------------------------------------

class ORRuleFusion(BaseFusionMethod):
    """Classifies an image as defective if YOLO OR PatchCore detects a defect."""

    def __init__(
        self,
        yolo_fuser: Optional[YOLOOnlyFusion] = None,
        pc_fuser: Optional[PatchCoreOnlyFusion] = None,
    ) -> None:
        super().__init__("or_rule")
        self.yolo_fuser = yolo_fuser or YOLOOnlyFusion()
        self.pc_fuser = pc_fuser or PatchCoreOnlyFusion()
        self.operating_threshold = 1.0  # triggers when max ratio >= 1.0

    def fit(self, val_df: pd.DataFrame) -> "ORRuleFusion":
        self.yolo_fuser.fit(val_df)
        self.pc_fuser.fit(val_df)
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        self.yolo_fuser.calibrate_operating_point(clean_val_df)
        self.pc_fuser.calibrate_operating_point(clean_val_df)
        self.operating_threshold = 1.0
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        # Continuous normalized score: max of normalized thresholds
        y_scores = self.yolo_fuser.predict_score(df)
        pc_scores = self.pc_fuser.predict_score(df)

        y_tau = max(self.yolo_fuser.operating_threshold, 1e-4)
        pc_tau = max(self.pc_fuser.operating_threshold, 1e-4)

        norm_y = y_scores / y_tau
        norm_pc = pc_scores / pc_tau
        return np.maximum(norm_y, norm_pc).astype(np.float32)

    def predict_binary(self, df: pd.DataFrame) -> np.ndarray:
        y_bin = self.yolo_fuser.predict_binary(df)
        pc_bin = self.pc_fuser.predict_binary(df)
        return np.bitwise_or(y_bin, pc_bin).astype(int)


# ---------------------------------------------------------------------------
# 4. Max of Z-Scored Scores
# ---------------------------------------------------------------------------

class MaxZScoreFusion(BaseFusionMethod):
    """Z-scores both branches on clean validation normal statistics, then takes max."""

    def __init__(self) -> None:
        super().__init__("max_zscore")
        self.y_mu: float = 0.0
        self.y_std: float = 1.0

    def fit(self, val_df: pd.DataFrame) -> "MaxZScoreFusion":
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        good_mask = clean_val_df["label"] == "good"
        y_good = clean_val_df.loc[good_mask, "yolo_max_conf"].values
        self.y_mu = float(np.mean(y_good)) if len(y_good) > 0 else 0.0
        self.y_std = float(np.std(y_good)) if len(y_good) > 1 else 1.0
        self.y_std = max(self.y_std, 1e-3)

        y_true = (clean_val_df["label"] == "defective").astype(int).values
        scores = self.predict_score(clean_val_df)
        self.operating_threshold = _find_best_f1_threshold(
            y_true, scores, default_tau=2.0
        )
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        z_pc = df["pc_score_zscore"].values.astype(np.float32)
        z_yolo = ((df["yolo_max_conf"].values - self.y_mu) / self.y_std).astype(np.float32)
        return np.maximum(z_yolo, z_pc)


# ---------------------------------------------------------------------------
# 5. Average of Z-Scored Scores
# ---------------------------------------------------------------------------

class AverageZScoreFusion(BaseFusionMethod):
    """Averages z-scored scores from both branches."""

    def __init__(self) -> None:
        super().__init__("average_zscore")
        self.y_mu: float = 0.0
        self.y_std: float = 1.0

    def fit(self, val_df: pd.DataFrame) -> "AverageZScoreFusion":
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        good_mask = clean_val_df["label"] == "good"
        y_good = clean_val_df.loc[good_mask, "yolo_max_conf"].values
        self.y_mu = float(np.mean(y_good)) if len(y_good) > 0 else 0.0
        self.y_std = float(np.std(y_good)) if len(y_good) > 1 else 1.0
        self.y_std = max(self.y_std, 1e-3)

        y_true = (clean_val_df["label"] == "defective").astype(int).values
        scores = self.predict_score(clean_val_df)
        self.operating_threshold = _find_best_f1_threshold(
            y_true, scores, default_tau=1.0
        )
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        z_pc = df["pc_score_zscore"].values.astype(np.float32)
        z_yolo = ((df["yolo_max_conf"].values - self.y_mu) / self.y_std).astype(np.float32)
        return (0.5 * (z_yolo + z_pc)).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Logistic Regression (Branch Features Only)
# ---------------------------------------------------------------------------

class LogisticRegressionBranchFusion(BaseFusionMethod):
    """Learned fusion via Logistic Regression on branch outputs only."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__("logistic_regression_branch")
        self.seed = seed
        self.feature_names = BRANCH_FEATURES
        self.pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, random_state=self.seed, max_iter=1000),
        )

    def fit(self, val_df: pd.DataFrame) -> "LogisticRegressionBranchFusion":
        X = val_df[self.feature_names].values
        y = (val_df["label"] == "defective").astype(int).values
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        y_true = (clean_val_df["label"] == "defective").astype(int).values
        scores = self.predict_score(clean_val_df)
        self.operating_threshold = _find_best_f1_threshold(
            y_true, scores, default_tau=0.50
        )
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_names].values
        probs = self.pipeline.predict_proba(X)
        return probs[:, 1].astype(np.float32)


# ---------------------------------------------------------------------------
# 7. Logistic Regression (Branch + Condition Features)
# ---------------------------------------------------------------------------

class LogisticRegressionBranchConditionFusion(BaseFusionMethod):
    """Condition-aware learned fusion via Logistic Regression on branch + optical features."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__("logistic_regression_branch_condition")
        self.seed = seed
        self.feature_names = ALL_FEATURES
        self.pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, random_state=self.seed, max_iter=1000),
        )

    def fit(self, val_df: pd.DataFrame) -> "LogisticRegressionBranchConditionFusion":
        X = val_df[self.feature_names].values
        y = (val_df["label"] == "defective").astype(int).values
        self.pipeline.fit(X, y)
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        y_true = (clean_val_df["label"] == "defective").astype(int).values
        scores = self.predict_score(clean_val_df)
        self.operating_threshold = _find_best_f1_threshold(
            y_true, scores, default_tau=0.50
        )
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_names].values
        probs = self.pipeline.predict_proba(X)
        return probs[:, 1].astype(np.float32)


# ---------------------------------------------------------------------------
# 8. HistGradientBoosting (Branch + Condition Features)
# ---------------------------------------------------------------------------

class HistGradientBoostingFusion(BaseFusionMethod):
    """Non-linear learned condition-aware fusion using HistGradientBoostingClassifier."""

    def __init__(self, seed: int = 42) -> None:
        super().__init__("hist_gradient_boosting")
        self.seed = seed
        self.feature_names = ALL_FEATURES
        self.model = HistGradientBoostingClassifier(
            max_iter=100,
            random_state=self.seed,
            min_samples_leaf=5,
        )

    def fit(self, val_df: pd.DataFrame) -> "HistGradientBoostingFusion":
        X = val_df[self.feature_names].values
        y = (val_df["label"] == "defective").astype(int).values
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def calibrate_operating_point(self, clean_val_df: pd.DataFrame) -> float:
        y_true = (clean_val_df["label"] == "defective").astype(int).values
        scores = self.predict_score(clean_val_df)
        self.operating_threshold = _find_best_f1_threshold(
            y_true, scores, default_tau=0.50
        )
        return self.operating_threshold

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_names].values
        probs = self.model.predict_proba(X)
        return probs[:, 1].astype(np.float32)


# ---------------------------------------------------------------------------
# Factory & Evaluation Orchestrator
# ---------------------------------------------------------------------------

def get_all_fusion_methods(seed: int = 42) -> Dict[str, BaseFusionMethod]:
    """Instantiate all 8 fusion methods."""
    return {
        "yolo_only": YOLOOnlyFusion(),
        "patchcore_only": PatchCoreOnlyFusion(),
        "or_rule": ORRuleFusion(),
        "max_zscore": MaxZScoreFusion(),
        "average_zscore": AverageZScoreFusion(),
        "logistic_regression_branch": LogisticRegressionBranchFusion(seed=seed),
        "logistic_regression_branch_condition": LogisticRegressionBranchConditionFusion(seed=seed),
        "hist_gradient_boosting": HistGradientBoostingFusion(seed=seed),
    }


def evaluate_fusion_suite(
    df: pd.DataFrame,
    seed: int = 42,
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """Train all fusion methods on val rows and evaluate on test rows per shift and level.

    Zero-Leakage Assurance:
        Asserts train (val) and evaluation (test) rows and image IDs are strictly disjoint.

    Returns:
        Structured results dictionary with calibration operating points,
        clean metrics, and per-shift-and-level evaluations.
    """
    if category is not None:
        df = df[df["category"] == category].copy()

    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    # ACCEPTANCE CRITERION ASSERTION: Training and evaluation rows must be disjoint
    train_images = set(val_df["image_id"].unique())
    test_images = set(test_df["image_id"].unique())
    assert train_images.isdisjoint(test_images), (
        f"DATA LEAKAGE DETECTED: {len(train_images & test_images)} images overlap "
        f"between validation and test partitions!"
    )
    assert set(val_df.index).isdisjoint(set(test_df.index)), "Row indices must be disjoint!"

    clean_val_df = val_df[val_df["shift_level"] == 0].copy()
    methods = get_all_fusion_methods(seed=seed)

    # 1. Fit & calibrate operating points
    operating_points: Dict[str, float] = {}
    for name, method in methods.items():
        method.fit(val_df)
        tau = method.calibrate_operating_point(clean_val_df)
        operating_points[name] = float(tau)

    # 2. Evaluate on clean test set
    clean_test_df = test_df[test_df["shift_level"] == 0].copy()
    clean_results: Dict[str, Dict[str, float]] = {}
    for name, method in methods.items():
        clean_results[name] = method.evaluate(clean_test_df)

    # 3. Evaluate across all shift names and levels
    shift_results: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {
        name: {} for name in methods
    }

    unique_shifts = sorted(test_df["shift_name"].unique())
    unique_levels = sorted(test_df["shift_level"].unique())

    for shift_name in unique_shifts:
        for name in methods:
            shift_results[name][shift_name] = {}

        for level in unique_levels:
            lvl_key = int(level)
            subset = test_df[
                (test_df["shift_name"] == shift_name) & (test_df["shift_level"] == level)
            ]
            if len(subset) == 0:
                continue

            for name, method in methods.items():
                metrics = method.evaluate(subset)
                shift_results[name][shift_name][lvl_key] = metrics

    return {
        "category": category,
        "operating_points": operating_points,
        "clean_results": clean_results,
        "shift_results": shift_results,
        "num_val_rows": len(val_df),
        "num_test_rows": len(test_df),
        "num_unique_val_images": len(train_images),
        "num_unique_test_images": len(test_images),
    }
