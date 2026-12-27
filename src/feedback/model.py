"""XGBoost multiclass feedback model with stratified 3-fold CV and cold-start guard."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.feedback.features import select_features_by_mutual_info

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

LABEL_TO_CLASS = {-1: 0, 0: 1, 1: 2}
CLASS_TO_LABEL = {0: -1, 1: 0, 2: 1}

DEFAULT_FEEDBACK_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "grid_size": 4,
    "min_samples": 50,
    "model_path": "artifacts/feedback_xgb.joblib",
    "store_path": "data/feedback/feedback.parquet",
    "cv_folds": 3,
    "suppress_factor": 0.0,
    "emphasize_factor": 1.5,
}


def load_feedback_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load the `feedback` section from YAML config with defaults."""
    target = Path(config_path) if config_path else (_REPO_ROOT / "configs" / "config.yaml")
    merged = copy.deepcopy(DEFAULT_FEEDBACK_CONFIG)
    if target.exists():
        with open(target, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        section = raw.get("feedback", {}) or {}
        merged.update(section)
    return merged


class FeedbackModel:
    """Multiclass XGBoost quadrant feedback classifier with cold-start guard."""

    def __init__(
        self,
        min_samples: int = 50,
        cv_folds: int = 3,
        seed: int = 42,
    ) -> None:
        self.min_samples = int(min_samples)
        self.cv_folds = int(cv_folds)
        self.seed = int(seed)

        self.is_active: bool = False
        self.cold_start_reason: Optional[str] = "Model not trained"
        self.selected_indices: Optional[np.ndarray] = None
        self.classes_present: List[int] = []
        self.class_to_local: Dict[int, int] = {}
        self.local_to_label: Dict[int, int] = {}
        self.classifier: Optional[XGBClassifier] = None
        self.cv_auc_roc: Optional[float] = None
        self.num_train_samples: int = 0

    def _build_xgb(self, num_classes: int) -> XGBClassifier:
        if num_classes <= 2:
            return XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=self.seed,
                n_jobs=1,
            )
        return XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
            random_state=self.seed,
            n_jobs=1,
        )

    def fit(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Fit MI feature selector and XGBoost classifier with stratified k-fold CV.

        Args:
            X: Feature matrix of shape (N, D).
            labels: Raw feedback labels in {-1, 0, +1}.

        Returns:
            Training report dictionary with `is_active`, `cv_auc_roc`, `num_samples`,
            `num_selected_features`, and `cold_start_reason`.
        """
        X = np.asarray(X, dtype=np.float32)
        labels_arr = np.asarray(labels, dtype=np.int32)
        n_samples = len(labels_arr)
        self.num_train_samples = n_samples

        unique_labels = sorted(set(int(v) for v in labels_arr))
        if n_samples < self.min_samples:
            self.is_active = False
            self.cold_start_reason = (
                f"Cold-start guard: {n_samples} feedback samples < min_samples ({self.min_samples})."
            )
            return {
                "is_active": False,
                "num_samples": n_samples,
                "cv_auc_roc": None,
                "num_selected_features": 0,
                "cold_start_reason": self.cold_start_reason,
            }

        if len(unique_labels) < 2:
            self.is_active = False
            self.cold_start_reason = (
                f"Cold-start guard: only 1 feedback class present ({unique_labels})."
            )
            return {
                "is_active": False,
                "num_samples": n_samples,
                "cv_auc_roc": None,
                "num_selected_features": 0,
                "cold_start_reason": self.cold_start_reason,
            }

        # Map present labels cleanly to 0..C-1
        self.classes_present = unique_labels
        self.class_to_local = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.local_to_label = {idx: lbl for idx, lbl in enumerate(unique_labels)}
        y_local = np.array([self.class_to_local[int(v)] for v in labels_arr], dtype=np.int32)
        num_classes = len(unique_labels)

        # Stratified k-fold CV (k=3 by default) with leak-free MI selection inside each fold
        min_class_count = int(min(np.bincount(y_local)))
        n_splits = min(self.cv_folds, min_class_count)
        fold_aucs: List[float] = []

        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            for tr_idx, va_idx in skf.split(X, y_local):
                X_tr, y_tr = X[tr_idx], y_local[tr_idx]
                X_va, y_va = X[va_idx], y_local[va_idx]

                X_tr_sel, sel_cols, _ = select_features_by_mutual_info(X_tr, y_tr, seed=self.seed)
                X_va_sel = X_va[:, sel_cols]

                clf = self._build_xgb(num_classes)
                clf.fit(X_tr_sel, y_tr)
                probs = clf.predict_proba(X_va_sel)

                if len(set(y_va.tolist())) == num_classes:
                    if num_classes == 2:
                        auc = float(roc_auc_score(y_va, probs[:, 1]))
                    else:
                        auc = float(roc_auc_score(y_va, probs, multi_class="ovr", average="macro"))
                    fold_aucs.append(auc)

        self.cv_auc_roc = float(np.mean(fold_aucs)) if fold_aucs else None

        # Fit final MI selector + XGBoost model on all training feedback records
        X_sel, sel_cols, _ = select_features_by_mutual_info(X, y_local, seed=self.seed)
        self.selected_indices = sel_cols
        self.classifier = self._build_xgb(num_classes)
        self.classifier.fit(X_sel, y_local)
        self.is_active = True
        self.cold_start_reason = None

        return {
            "is_active": True,
            "num_samples": n_samples,
            "cv_folds_evaluated": len(fold_aucs),
            "cv_auc_roc": self.cv_auc_roc,
            "num_selected_features": int(len(sel_cols)),
            "classes_present": self.classes_present,
            "cold_start_reason": None,
        }

    def predict_quadrants(self, X: np.ndarray) -> np.ndarray:
        """Predict quadrant adjustments in {-1, 0, +1}; returns all 0s if inactive."""
        n = len(X)
        if not self.is_active or self.classifier is None or self.selected_indices is None:
            return np.zeros(n, dtype=np.int32)

        X_sel = np.asarray(X, dtype=np.float32)[:, self.selected_indices]
        preds_local = self.classifier.predict(X_sel)
        return np.array([self.local_to_label[int(c)] for c in preds_local], dtype=np.int32)

    def save(self, path: Union[str, Path]) -> Path:
        """Persist trained FeedbackModel artifact via joblib."""
        target = Path(path)
        if not target.is_absolute():
            target = _REPO_ROOT / target
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, str(target))
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeedbackModel":
        """Load persisted FeedbackModel artifact, returning inactive model if missing."""
        target = Path(path)
        if not target.is_absolute():
            target = _REPO_ROOT / target
        if not target.exists():
            return cls()
        loaded = joblib.load(str(target))
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected FeedbackModel in {target}, got {type(loaded)}")
        return loaded
