"""Experiment runner module for OmniInspect-AI.

Loops over categories, seeds, and the full shift grid.
Computes comprehensive metrics with 95% bootstrap confidence intervals over test images.
Saves all experiment results to CSV files:
- results/benchmark_metrics.csv
- results/risk_coverage.csv
- results/ablation.csv
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.fusion import get_all_fusion_methods
from src.triage import (
    TriagePolicy,
    compute_risk_coverage_curve,
    compute_triage_metrics,
)


def compute_bootstrap_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    tau: float,
    n_bootstraps: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute empirical metrics and 95% bootstrap confidence intervals over test images.

    Args:
        y_true: Ground truth binary labels (0 = good, 1 = defective).
        scores: Continuous defect scores.
        tau: Clean-calibrated decision threshold.
        n_bootstraps: Number of bootstrap iterations.
        seed: Random seed for bootstrap sampling.

    Returns:
        Dict containing mean and [low, high] 95% CIs for AUROC, FPR, and F1.
    """
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float32)
    n = len(y_true)

    # Point estimates
    preds = (scores >= tau).astype(int)
    point_auroc = float(roc_auc_score(y_true, scores)) if len(set(y_true)) > 1 else 1.0

    norm_mask = y_true == 0
    point_fpr = float(np.mean(preds[norm_mask])) if norm_mask.sum() > 0 else 0.0
    point_f1 = float(f1_score(y_true, preds, zero_division=0))
    point_prec = float(precision_score(y_true, preds, zero_division=0))
    point_rec = float(recall_score(y_true, preds, zero_division=0))

    if n < 2 or n_bootstraps < 2:
        return {
            "auroc_mean": point_auroc,
            "auroc_ci_low": point_auroc,
            "auroc_ci_high": point_auroc,
            "fpr_mean": point_fpr,
            "fpr_ci_low": point_fpr,
            "fpr_ci_high": point_fpr,
            "f1_mean": point_f1,
            "f1_ci_low": point_f1,
            "f1_ci_high": point_f1,
            "precision": point_prec,
            "recall": point_rec,
            "threshold": tau,
        }

    rng = np.random.default_rng(seed)
    boot_indices = rng.choice(n, size=(n_bootstraps, n), replace=True)

    b_aurocs, b_fprs, b_f1s = [], [], []

    for idx in boot_indices:
        yb = y_true[idx]
        sb = scores[idx]

        if len(set(yb)) > 1:
            b_aurocs.append(float(roc_auc_score(yb, sb)))

        b_norm = yb == 0
        if b_norm.sum() > 0:
            b_fprs.append(float(np.mean(sb[b_norm] >= tau)))

        b_f1s.append(float(f1_score(yb, sb >= tau, zero_division=0)))

    # 95% Bootstrap percentiles
    auroc_low = float(np.percentile(b_aurocs, 2.5)) if b_aurocs else point_auroc
    auroc_high = float(np.percentile(b_aurocs, 97.5)) if b_aurocs else point_auroc

    fpr_low = float(np.percentile(b_fprs, 2.5)) if b_fprs else point_fpr
    fpr_high = float(np.percentile(b_fprs, 97.5)) if b_fprs else point_fpr

    f1_low = float(np.percentile(b_f1s, 2.5)) if b_f1s else point_f1
    f1_high = float(np.percentile(b_f1s, 97.5)) if b_f1s else point_f1

    return {
        "auroc_mean": point_auroc,
        "auroc_ci_low": auroc_low,
        "auroc_ci_high": auroc_high,
        "fpr_mean": point_fpr,
        "fpr_ci_low": fpr_low,
        "fpr_ci_high": fpr_high,
        "f1_mean": point_f1,
        "f1_ci_low": f1_low,
        "f1_ci_high": f1_high,
        "precision": point_prec,
        "recall": point_rec,
        "threshold": tau,
    }


def run_experiment_suite(
    feature_table_path: Path,
    output_dir: Path,
    categories: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    n_bootstraps: int = 500,
    quiet: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute complete benchmark runner across categories, seeds, and full shift grid.

    Saves:
        output_dir / "benchmark_metrics.csv"
        output_dir / "risk_coverage.csv"
        output_dir / "ablation.csv"

    Returns:
        Tuple of (df_metrics, df_rc, df_ablation).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    full_df = pq.read_table(str(feature_table_path)).to_pandas()

    if categories is None:
        categories = sorted(full_df["category"].unique())
    if seeds is None:
        seeds = [42]

    metrics_records = []
    rc_records = []
    ablation_records = []

    for cat in categories:
        cat_df = full_df[full_df["category"] == cat].copy()
        if len(cat_df) == 0:
            if not quiet:
                print(f"Skipping {cat}: no rows in feature table.")
            continue

        val_df = cat_df[cat_df["split"] == "val"].copy()
        test_df = cat_df[cat_df["split"] == "test"].copy()
        val_clean = val_df[val_df["shift_level"] == 0].copy()

        # Zero-leakage sanity check
        assert set(val_df["image_id"]).isdisjoint(set(test_df["image_id"])), (
            f"Data leakage detected for category {cat}!"
        )

        for seed in seeds:
            if not quiet:
                print(f"\n--- Running Category: {cat} (Seed: {seed}) ---")

            methods = get_all_fusion_methods(seed=seed)
            policies = {}

            # Fit methods & policies on val
            for m_name, method in methods.items():
                method.fit(val_df)
                tau = method.calibrate_operating_point(val_clean)
                val_scores = method.predict_score(val_df)

                policy = TriagePolicy(operating_threshold=tau)
                policy.calibrate(val_df, val_scores, operating_threshold=tau)
                policies[m_name] = policy

            # Iterate over full shift grid on test set
            unique_shifts = sorted(test_df["shift_name"].unique())
            unique_levels = sorted(test_df["shift_level"].unique())

            for s_name in unique_shifts:
                for lvl in unique_levels:
                    sub = test_df[(test_df["shift_name"] == s_name) & (test_df["shift_level"] == lvl)]
                    if len(sub) == 0:
                        continue

                    y_sub = (sub["label"] == "defective").astype(int).values
                    nov_sub = sub["novelty"].values
                    dists_sub = sub["pc_knn_dist_to_normal"].values

                    for m_name, method in methods.items():
                        scores = method.predict_score(sub)
                        tau = policies[m_name].operating_threshold

                        # 1. Benchmark metrics with bootstrap CIs
                        b_res = compute_bootstrap_metrics(
                            y_sub, scores, tau=tau, n_bootstraps=n_bootstraps, seed=seed
                        )
                        metrics_records.append({
                            "category": cat,
                            "seed": seed,
                            "method": m_name,
                            "shift_name": s_name,
                            "shift_level": int(lvl),
                            **b_res,
                        })

                        # 2. Risk-coverage curves (computed per shift)
                        rc = compute_risk_coverage_curve(scores, y_sub, operating_threshold=tau, num_points=25)
                        for cov, r in zip(rc["coverages"], rc["risks"]):
                            rc_records.append({
                                "category": cat,
                                "seed": seed,
                                "method": m_name,
                                "shift_name": s_name,
                                "shift_level": int(lvl),
                                "coverage": float(cov),
                                "risk": float(r),
                                "aurc": float(rc["aurc"]),
                            })

                        # 3. Ablation records (Branch Only vs Branch + Condition vs Tree)
                        if m_name in [
                            "logistic_regression_branch",
                            "logistic_regression_branch_condition",
                            "hist_gradient_boosting",
                        ]:
                            decisions = policies[m_name].predict(scores, dists_sub, enable_review=True)
                            t_metrics = compute_triage_metrics(y_sub, decisions, nov_sub)
                            ablation_records.append({
                                "category": cat,
                                "seed": seed,
                                "variant": m_name,
                                "shift_name": s_name,
                                "shift_level": int(lvl),
                                "auroc": b_res["auroc_mean"],
                                "f1": b_res["f1_mean"],
                                "precision": b_res["precision"],
                                "recall": b_res["recall"],
                                "review_rate": t_metrics["review_rate"],
                                "unknown_defect_recall_caught": t_metrics["unknown_defect_recall_caught"],
                                "aurc": rc["aurc"],
                            })

    df_metrics = pd.DataFrame(metrics_records)
    df_rc = pd.DataFrame(rc_records)
    df_ablation = pd.DataFrame(ablation_records)

    df_metrics.to_csv(output_dir / "benchmark_metrics.csv", index=False)
    df_rc.to_csv(output_dir / "risk_coverage.csv", index=False)
    df_ablation.to_csv(output_dir / "ablation.csv", index=False)

    if not quiet:
        print(f"\n[OK] Saved benchmark_metrics.csv ({len(df_metrics)} rows)")
        print(f"[OK] Saved risk_coverage.csv ({len(df_rc)} rows)")
        print(f"[OK] Saved ablation.csv ({len(df_ablation)} rows)")

    return df_metrics, df_rc, df_ablation

