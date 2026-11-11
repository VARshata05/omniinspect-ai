"""Triage policy and risk-coverage Selective Classification for OmniInspect-AI.

Implements 3-way triage:
- ACCEPT: Confirmed defect-free (score < t_low & condition within bounds)
- REJECT: Confirmed defective (score >= t_high & condition within bounds)
- REVIEW: Human inspection queue (borderline score t_low <= score < t_high OR
          embedding condition distance exceeds validation-derived cutoff)

Calibration Protocol (Zero-Leakage):
- t_low: picked from validation data so that <= 2% of accepted items are defective.
- t_high: picked from validation data so that rejected items have >= 90% precision.
- embedding_cutoff: derived from clean validation normal samples (95th percentile).

Acceptance Invariant:
- With review rate set to 0 (enable_review=False), decisions collapse to binary
  thresholding at tau, exactly reproducing Prompt 6 decisions.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


class TriageDecision(str, Enum):
    """3-Way Triage Decisions."""
    ACCEPT = "ACCEPT"  # Confirmed normal product -> automated acceptance
    REJECT = "REJECT"  # Confirmed defect -> automated rejection
    REVIEW = "REVIEW"  # Borderline score or optical distortion -> human expert queue


class TriagePolicy:
    """Config-driven 3-way triage policy with risk-constrained thresholding."""

    def __init__(
        self,
        max_accepted_defect_rate: float = 0.02,
        min_rejected_precision: float = 0.90,
        embedding_cutoff_percentile: float = 95.0,
        operating_threshold: float = 0.50,
    ) -> None:
        """Initialize TriagePolicy.

        Args:
            max_accepted_defect_rate: Maximum tolerable defect rate in accepted items (<= 2%).
            min_rejected_precision: Minimum required precision among rejected items (>= 90%).
            embedding_cutoff_percentile: Percentile of clean normal validation embedding
                                         distances used as the condition cutoff.
            operating_threshold: Default binary operating point tau from Prompt 6.
        """
        self.max_accepted_defect_rate = float(max_accepted_defect_rate)
        self.min_rejected_precision = float(min_rejected_precision)
        self.embedding_cutoff_percentile = float(embedding_cutoff_percentile)
        self.operating_threshold = float(operating_threshold)

        self.t_low: float = self.operating_threshold
        self.t_high: float = self.operating_threshold
        self.embedding_cutoff: float = float("inf")
        self.is_calibrated: bool = False

    def calibrate(
        self,
        val_df: pd.DataFrame,
        scores: np.ndarray,
        operating_threshold: Optional[float] = None,
    ) -> "TriagePolicy":
        """Calibrate t_low, t_high, and embedding cutoff on validation data.

        Args:
            val_df: Validation DataFrame with 'label' and 'pc_knn_dist_to_normal'.
            scores: Continuous defect scores computed on val_df.
            operating_threshold: Prompt 6 clean operating point tau.

        Returns:
            self with calibrated parameters.
        """
        if operating_threshold is not None:
            self.operating_threshold = float(operating_threshold)

        tau = self.operating_threshold
        y_val = (val_df["label"] == "defective").astype(int).values

        # 1. Calibrate t_low: pick max t <= tau such that defect rate in {s < t} <= max_accepted_defect_rate
        candidates_low = np.sort(scores[scores <= tau])
        if len(candidates_low) > 0:
            best_t_low = float(candidates_low[0])
            for c in candidates_low:
                acc_mask = scores < c
                if acc_mask.sum() > 0:
                    defect_rate = float(np.mean(y_val[acc_mask]))
                    if defect_rate <= self.max_accepted_defect_rate:
                        best_t_low = float(c)
                else:
                    best_t_low = float(c)
            self.t_low = best_t_low
        else:
            self.t_low = tau

        # 2. Calibrate t_high: pick min t >= tau such that precision in {s >= t} >= min_rejected_precision
        candidates_high = np.sort(scores[scores >= tau])[::-1]
        if len(candidates_high) > 0:
            best_t_high = float(candidates_high[0])
            for c in candidates_high:
                rej_mask = scores >= c
                if rej_mask.sum() > 0:
                    prec = float(np.mean(y_val[rej_mask]))
                    if prec >= self.min_rejected_precision:
                        best_t_high = float(c)
            self.t_high = best_t_high
        else:
            self.t_high = tau

        # Ensure valid ordering: t_low <= tau <= t_high
        self.t_low = min(self.t_low, tau)
        self.t_high = max(self.t_high, tau)

        # 3. Calibrate embedding distance condition cutoff on clean normal validation samples
        clean_normal_mask = (val_df["label"] == "good")
        if "shift_level" in val_df.columns:
            clean_normal_mask = clean_normal_mask & (val_df["shift_level"] == 0)

        if "pc_knn_dist_to_normal" in val_df.columns:
            norm_dists = val_df.loc[clean_normal_mask, "pc_knn_dist_to_normal"].values
            valid_dists = norm_dists[~np.isnan(norm_dists)]
            if len(valid_dists) > 0:
                self.embedding_cutoff = float(
                    np.percentile(valid_dists, self.embedding_cutoff_percentile)
                )
            else:
                self.embedding_cutoff = float("inf")
        else:
            self.embedding_cutoff = float("inf")

        self.is_calibrated = True
        return self

    def predict(
        self,
        scores: np.ndarray,
        embedding_distances: Optional[np.ndarray] = None,
        enable_review: bool = True,
    ) -> np.ndarray:
        """Assign 3-way triage decisions.

        Args:
            scores: Array of continuous defect scores.
            embedding_distances: Optional array of embedding condition distances.
            enable_review: If False, forces review rate to 0 by collapsing to
                           binary decisions at tau (matches Prompt 6 decisions).

        Returns:
            np.ndarray of strings with values 'ACCEPT', 'REJECT', or 'REVIEW'.
        """
        scores = np.asarray(scores, dtype=np.float32)
        n = len(scores)

        # Acceptance Criterion: with review rate set to 0, decisions match Prompt 6
        if not enable_review:
            decisions = np.where(scores >= self.operating_threshold, "REJECT", "ACCEPT")
            return decisions

        decisions = np.empty(n, dtype=object)

        # Vectorized triage assignment
        accept_mask = scores < self.t_low
        reject_mask = scores >= self.t_high
        borderline_mask = ~accept_mask & ~reject_mask

        decisions[accept_mask] = "ACCEPT"
        decisions[reject_mask] = "REJECT"
        decisions[borderline_mask] = "REVIEW"

        # Condition rule: force REVIEW if embedding distance exceeds validation cutoff
        if embedding_distances is not None and np.isfinite(self.embedding_cutoff):
            dists = np.asarray(embedding_distances, dtype=np.float32)
            ood_mask = dists > self.embedding_cutoff
            decisions[ood_mask] = "REVIEW"

        return decisions


# ---------------------------------------------------------------------------
# Triage Metrics Computation
# ---------------------------------------------------------------------------

def compute_triage_metrics(
    y_true: np.ndarray,
    decisions: np.ndarray,
    novelty: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute industrial triage inspection metrics.

    Args:
        y_true: Ground truth binary labels (0 = good, 1 = defective).
        decisions: Array of 'ACCEPT', 'REJECT', or 'REVIEW' strings.
        novelty: Optional array of novelty strings ('known', 'unknown', 'good').

    Returns:
        Dict with keys:
            review_rate                  – fraction of samples sent to review
            coverage                     – fraction of samples automated (1 - review_rate)
            missed_defects_count         – count of defective items accepted
            missed_defects_rate          – fraction of accepted items that are defective
            false_rejects_count          – count of good items rejected
            false_rejects_rate           – fraction of rejected items that are good
            unknown_defect_recall_rej    – recall of unknown defects in REJECT partition
            unknown_defect_recall_caught – recall of unknown defects caught (REJECT + REVIEW)
            risk                         – selective risk (error rate on covered items)
    """
    y_true = np.asarray(y_true, dtype=int)
    decisions = np.asarray(decisions, dtype=object)
    total = len(y_true)

    if total == 0:
        return {
            "review_rate": 0.0,
            "coverage": 1.0,
            "missed_defects_count": 0,
            "missed_defects_rate": 0.0,
            "false_rejects_count": 0,
            "false_rejects_rate": 0.0,
            "unknown_defect_recall_rej": 0.0,
            "unknown_defect_recall_caught": 0.0,
            "risk": 0.0,
        }

    acc_mask = decisions == "ACCEPT"
    rej_mask = decisions == "REJECT"
    rev_mask = decisions == "REVIEW"

    n_acc = int(acc_mask.sum())
    n_rej = int(rej_mask.sum())
    n_rev = int(rev_mask.sum())
    n_covered = n_acc + n_rej

    # Review rate and coverage
    review_rate = float(n_rev / total)
    coverage = float(n_covered / total)

    # Missed defects in accepted
    missed_count = int(np.sum(y_true[acc_mask] == 1))
    missed_rate = float(missed_count / n_acc) if n_acc > 0 else 0.0

    # False rejects in rejected
    false_rej_count = int(np.sum(y_true[rej_mask] == 0))
    false_rej_rate = float(false_rej_count / n_rej) if n_rej > 0 else 0.0

    # Selective classification risk: errors on covered items
    covered_errors = missed_count + false_rej_count
    risk = float(covered_errors / n_covered) if n_covered > 0 else 0.0

    # Unknown defect recall
    un_rej_rec = 0.0
    un_caught_rec = 0.0
    if novelty is not None:
        novelty_arr = np.asarray(novelty, dtype=object)
        un_mask = novelty_arr == "unknown"
        n_un = int(un_mask.sum())
        if n_un > 0:
            un_rej_rec = float(np.sum(un_mask & rej_mask) / n_un)
            un_caught_rec = float(np.sum(un_mask & (rej_mask | rev_mask)) / n_un)

    return {
        "review_rate": review_rate,
        "coverage": coverage,
        "missed_defects_count": missed_count,
        "missed_defects_rate": missed_rate,
        "false_rejects_count": false_rej_count,
        "false_rejects_rate": false_rej_rate,
        "unknown_defect_recall_rej": un_rej_rec,
        "unknown_defect_recall_caught": un_caught_rec,
        "risk": risk,
        "num_total": total,
        "num_accepted": n_acc,
        "num_rejected": n_rej,
        "num_reviewed": n_rev,
    }


# ---------------------------------------------------------------------------
# Risk-Coverage Curve Computation
# ---------------------------------------------------------------------------

def compute_risk_coverage_curve(
    scores: np.ndarray,
    y_true: np.ndarray,
    operating_threshold: float = 0.50,
    num_points: int = 50,
) -> Dict[str, Any]:
    """Compute the empirical Risk-Coverage curve and AURC (Geifman & El-Yaniv, 2017).

    Args:
        scores: Array of continuous defect scores.
        y_true: Ground truth binary labels (0 = good, 1 = defective).
        operating_threshold: Binary decision threshold tau.
        num_points: Number of coverage evaluation steps.

    Returns:
        Dict with keys:
            coverages – list of coverage fractions C in [0.05, 1.0]
            risks     – list of error rates on covered samples
            aurc      – Area Under the Risk-Coverage Curve
    """
    scores = np.asarray(scores, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=int)
    n = len(scores)

    if n == 0:
        return {"coverages": [1.0], "risks": [0.0], "aurc": 0.0}

    # Prediction at operating point
    preds = (scores >= operating_threshold).astype(int)
    correct = (preds == y_true).astype(int)

    # Confidence: distance to decision boundary |score - tau|
    confidence = np.abs(scores - operating_threshold)
    sorted_order = np.argsort(confidence)[::-1]  # highest confidence first

    coverages: List[float] = []
    risks: List[float] = []

    target_coverages = np.linspace(0.05, 1.0, num_points)
    for c in target_coverages:
        k = max(1, int(np.ceil(c * n)))
        selected_indices = sorted_order[:k]
        errors = k - np.sum(correct[selected_indices])
        risk = float(errors / k)

        coverages.append(float(k / n))
        risks.append(risk)

    # AURC (trapezoidal integration across coverage range)
    aurc = float(np.trapezoid(risks, coverages))

    return {
        "coverages": coverages,
        "risks": risks,
        "aurc": aurc,
    }

