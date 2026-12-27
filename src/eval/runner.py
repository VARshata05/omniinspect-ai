"""Experiment runner module for OmniInspect-AI.

Loops over categories, seeds, and the full shift grid.
Reads per-(category, seed) feature tables when present (falling back to combined feature_table.parquet).
Saves both per-(category, seed) CSVs (resumable via --skip-existing) and aggregated CSVs:
- results/benchmark_metrics.csv
- results/risk_coverage.csv
- results/ablation.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from src.utils.artifacts import feature_table_path, get_category_seed_tag


def compute_bootstrap_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    tau: float,
    n_bootstraps: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute empirical metrics and 95% bootstrap confidence intervals over test images."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=np.float32)
    n = len(y_true)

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
    feature_table_path_arg: Optional[Path],
    output_dir: Path,
    categories: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    n_bootstraps: int = 500,
    skip_existing: bool = False,
    quiet: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute complete benchmark runner across categories, seeds, and full shift grid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_df: Optional[pd.DataFrame] = None
    if feature_table_path_arg is not None and feature_table_path_arg.exists():
        combined_df = pq.read_table(str(feature_table_path_arg)).to_pandas()

    if categories is None:
        if combined_df is not None:
            categories = sorted(combined_df["category"].unique())
        else:
            categories = ["bottle", "hazelnut", "tile"]
    if seeds is None:
        seeds = [42, 123, 456]

    all_metrics_dfs: List[pd.DataFrame] = []
    all_rc_dfs: List[pd.DataFrame] = []
    all_ablation_dfs: List[pd.DataFrame] = []

    for cat in categories:
        for seed in seeds:
            tag = get_category_seed_tag(cat, seed)
            m_csv = output_dir / f"benchmark_metrics_{tag}.csv"
            rc_csv = output_dir / f"risk_coverage_{tag}.csv"
            ab_csv = output_dir / f"ablation_{tag}.csv"

            if skip_existing and m_csv.exists() and rc_csv.exists() and ab_csv.exists():
                if not quiet:
                    print(f"[runner] Resumed cached CSVs for {tag}.")
                all_metrics_dfs.append(pd.read_csv(m_csv))
                all_rc_dfs.append(pd.read_csv(rc_csv))
                all_ablation_dfs.append(pd.read_csv(ab_csv))
                continue

            per_pq = feature_table_path(cat, seed, results_dir=output_dir)
            if per_pq.exists():
                sub_df = pq.read_table(str(per_pq)).to_pandas()
            elif combined_df is not None:
                if "seed" in combined_df.columns:
                    sub_df = combined_df[
                        (combined_df["category"] == cat) & (combined_df["seed"].astype(int) == int(seed))
                    ].copy()
                else:
                    sub_df = combined_df[combined_df["category"] == cat].copy()
            else:
                if not quiet:
                    print(f"[runner] Skipping {tag}: feature table not found.")
                continue

            if len(sub_df) == 0:
                if not quiet:
                    print(f"[runner] Skipping {tag}: 0 rows in feature table.")
                continue

            val_df = sub_df[sub_df["split"] == "val"].copy()
            test_df = sub_df[sub_df["split"] == "test"].copy()
            val_clean = val_df[val_df["shift_level"] == 0].copy()

            assert set(val_df["image_id"]).isdisjoint(set(test_df["image_id"])), (
                f"Data leakage detected for {tag}!"
            )

            if not quiet:
                print(f"\n--- Running Category: {cat} (Seed: {seed}) ---")

            methods = get_all_fusion_methods(seed=seed)
            policies = {}
            for m_name, method in methods.items():
                method.fit(val_df)
                tau = method.calibrate_operating_point(val_clean)
                val_scores = method.predict_score(val_df)

                policy = TriagePolicy(operating_threshold=tau)
                policy.calibrate(val_df, val_scores, operating_threshold=tau)
                policies[m_name] = policy

            metrics_records = []
            rc_records = []
            ablation_records = []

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

                        b_res = compute_bootstrap_metrics(
                            y_sub, scores, tau=tau, n_bootstraps=n_bootstraps, seed=seed
                        )
                        metrics_records.append({
                            "category": cat,
                            "seed": int(seed),
                            "method": m_name,
                            "shift_name": s_name,
                            "shift_level": int(lvl),
                            **b_res,
                        })

                        rc = compute_risk_coverage_curve(scores, y_sub, operating_threshold=tau, num_points=25)
                        for cov, r in zip(rc["coverages"], rc["risks"]):
                            rc_records.append({
                                "category": cat,
                                "seed": int(seed),
                                "method": m_name,
                                "shift_name": s_name,
                                "shift_level": int(lvl),
                                "coverage": float(cov),
                                "risk": float(r),
                                "aurc": float(rc["aurc"]),
                            })

                        if m_name in [
                            "logistic_regression_branch",
                            "logistic_regression_branch_condition",
                            "hist_gradient_boosting",
                        ]:
                            decisions = policies[m_name].predict(scores, dists_sub, enable_review=True)
                            t_metrics = compute_triage_metrics(y_sub, decisions, nov_sub)
                            ablation_records.append({
                                "category": cat,
                                "seed": int(seed),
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

            df_m_combo = pd.DataFrame(metrics_records)
            df_rc_combo = pd.DataFrame(rc_records)
            df_ab_combo = pd.DataFrame(ablation_records)

            df_m_combo.to_csv(m_csv, index=False)
            df_rc_combo.to_csv(rc_csv, index=False)
            df_ab_combo.to_csv(ab_csv, index=False)

            all_metrics_dfs.append(df_m_combo)
            all_rc_dfs.append(df_rc_combo)
            all_ablation_dfs.append(df_ab_combo)

            if not quiet:
                print(f"[runner] Saved {tag} CSVs ({len(df_m_combo)} metrics rows).")

    df_metrics = pd.concat(all_metrics_dfs, ignore_index=True) if all_metrics_dfs else pd.DataFrame()
    df_rc = pd.concat(all_rc_dfs, ignore_index=True) if all_rc_dfs else pd.DataFrame()
    df_ablation = pd.concat(all_ablation_dfs, ignore_index=True) if all_ablation_dfs else pd.DataFrame()

    df_metrics.to_csv(output_dir / "benchmark_metrics.csv", index=False)
    df_rc.to_csv(output_dir / "risk_coverage.csv", index=False)
    df_ablation.to_csv(output_dir / "ablation.csv", index=False)

    if not quiet:
        print(f"\n[OK] Saved benchmark_metrics.csv ({len(df_metrics)} rows)")
        print(f"[OK] Saved risk_coverage.csv ({len(df_rc)} rows)")
        print(f"[OK] Saved ablation.csv ({len(df_ablation)} rows)")

    return df_metrics, df_rc, df_ablation
