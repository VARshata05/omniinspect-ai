"""Evaluate 3-way triage and risk-coverage curves per (category, seed) (Prompt 7).

Verifies Acceptance Criterion for every combo:
with review rate set to 0, decisions match Prompt 6 decisions.

Output
------
  results/triage_eval_{category}_seed{seed}.json  (per combo)
  results/triage_eval.json                        (aggregated per-combo dict + runs)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(_REPO_ROOT / "results" / ".matplotlib"))

from src.fusion import get_all_fusion_methods
from src.triage import (
    TriagePolicy,
    compute_risk_coverage_curve,
    compute_triage_metrics,
)
from src.utils.artifacts import feature_table_path, get_category_seed_tag, load_split_with_hash


def _format_table(header: List[str], rows: List[List[str]]) -> str:
    col_widths = [len(h) for h in header]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    lines = [sep]
    lines.append("| " + " | ".join(f"{h:<{col_widths[i]}}" for i, h in enumerate(header)) + " |")
    lines.append(sep)
    for row in rows:
        lines.append("| " + " | ".join(f"{str(val):<{col_widths[i]}}" for i, val in enumerate(row)) + " |")
    lines.append(sep)
    return "\n".join(lines)


def evaluate_triage_combo(
    category: str,
    seed: int,
    cfg: Dict[str, Any],
    res_dir: Path,
    splits_dir: Path,
    fallback_parquet: Path,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    tag = get_category_seed_tag(category, seed)
    per_out = res_dir / f"triage_eval_{tag}.json"
    _, split_hash = load_split_with_hash(category, seed, splits_dir=splits_dir, verify_hash=True)

    if skip_existing and per_out.exists():
        with open(per_out, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("split_hash") == split_hash:
            print(f"[evaluate_triage] Resumed cached result for {tag} (split={split_hash[:8]}).")
            return cached

    per_parquet = feature_table_path(category, seed, results_dir=res_dir)
    input_path = per_parquet if per_parquet.exists() else fallback_parquet
    if not input_path.exists():
        raise FileNotFoundError(f"Feature table not found at {per_parquet} or {fallback_parquet}")

    triage_cfg = cfg.get("triage", {})
    max_acc_def = float(triage_cfg.get("max_accepted_defect_rate", 0.02))
    min_rej_prec = float(triage_cfg.get("min_rejected_precision", 0.90))
    emb_pct = float(triage_cfg.get("embedding_cutoff_percentile", 95.0))

    df = pq.read_table(str(input_path)).to_pandas()
    if "seed" in df.columns:
        df = df[(df["category"] == category) & (df["seed"].astype(int) == int(seed))].copy()
    else:
        df = df[df["category"] == category].copy()

    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    val_clean = val_df[val_df["shift_level"] == 0].copy()
    test_clean = test_df[test_df["shift_level"] == 0].copy()

    assert set(val_df["image_id"]).isdisjoint(set(test_df["image_id"])), (
        f"Leakage detected in triage eval for {tag}!"
    )

    methods = get_all_fusion_methods(seed=seed)
    policies: Dict[str, TriagePolicy] = {}

    print("\n" + "=" * 90)
    print(f"OmniInspect-AI: 3-Way Triage & Risk-Coverage Benchmark ({category.upper()} | seed={seed})")
    print(f"Constraints: Max Accepted Defect Rate <= {max_acc_def*100:.1f}%, Min Rejected Precision >= {min_rej_prec*100:.1f}%")
    print("=" * 90)

    for name, method in methods.items():
        method.fit(val_df)
        tau = method.calibrate_operating_point(val_clean)
        val_scores = method.predict_score(val_df)

        policy = TriagePolicy(
            max_accepted_defect_rate=max_acc_def,
            min_rejected_precision=min_rej_prec,
            embedding_cutoff_percentile=emb_pct,
            operating_threshold=tau,
        )
        policy.calibrate(val_df, val_scores, operating_threshold=tau)
        policies[name] = policy

    print("\n[Acceptance Verification: Review Rate = 0 vs Prompt 6 Decisions]")
    all_matched = True
    for name, method in methods.items():
        prompt6_preds = method.predict_binary(test_df)
        test_scores = method.predict_score(test_df)
        triage_decisions_zero_rev = policies[name].predict(test_scores, enable_review=False)
        triage_binary = np.where(triage_decisions_zero_rev == "REJECT", 1, 0)
        match = bool(np.array_equal(prompt6_preds, triage_binary))
        if not match:
            all_matched = False
        print(f"  {name:<38}: Match Prompt 6? {'OK' if match else 'MISMATCH'}")

    assert all_matched, f"Acceptance criterion failed for {tag}: Triage with review_rate=0 must match Prompt 6!"

    clean_header = [
        "Fusion Method", "t_low", "t_high", "Rev Rate",
        "Missed Defect Rate", "False Rej Rate", "Unknown Caught", "AURC",
    ]
    clean_rows = []
    clean_results: Dict[str, Any] = {}
    y_test_clean = (test_clean["label"] == "defective").astype(int).values
    novelty_clean = test_clean["novelty"].values
    dists_clean = test_clean["pc_knn_dist_to_normal"].values

    for name, method in methods.items():
        policy = policies[name]
        scores = method.predict_score(test_clean)
        decisions = policy.predict(scores, dists_clean, enable_review=True)

        metrics = compute_triage_metrics(y_test_clean, decisions, novelty_clean)
        rc_curve = compute_risk_coverage_curve(scores, y_test_clean, policy.operating_threshold)
        metrics["aurc"] = rc_curve["aurc"]
        metrics["risk_coverage_curve"] = rc_curve
        clean_results[name] = metrics

        clean_rows.append([
            name,
            f"{policy.t_low:.4f}",
            f"{policy.t_high:.4f}",
            f"{metrics['review_rate'] * 100:.1f}%",
            f"{metrics['missed_defects_rate'] * 100:.1f}% ({metrics['missed_defects_count']}/{metrics['num_accepted']})",
            f"{metrics['false_rejects_rate'] * 100:.1f}% ({metrics['false_rejects_count']}/{metrics['num_rejected']})",
            f"{metrics['unknown_defect_recall_caught'] * 100:.1f}%",
            f"{rc_curve['aurc']:.4f}",
        ])

    print("\n[1] Clean Test Inspection Triage Performance:")
    print(_format_table(clean_header, clean_rows))

    shift_results: Dict[str, Dict[str, Dict[int, Any]]] = {m: {} for m in methods}
    unique_shifts = sorted(test_df["shift_name"].unique())
    unique_levels = sorted(test_df["shift_level"].unique())

    for shift_name in unique_shifts:
        for m in methods:
            shift_results[m][shift_name] = {}
        for level in unique_levels:
            lvl_key = int(level)
            subset = test_df[(test_df["shift_name"] == shift_name) & (test_df["shift_level"] == level)]
            if len(subset) == 0:
                continue
            y_sub = (subset["label"] == "defective").astype(int).values
            nov_sub = subset["novelty"].values
            dists_sub = subset["pc_knn_dist_to_normal"].values

            for m_name, method in methods.items():
                policy = policies[m_name]
                scores = method.predict_score(subset)
                decisions = policy.predict(scores, dists_sub, enable_review=True)
                shift_results[m_name][shift_name][lvl_key] = compute_triage_metrics(y_sub, decisions, nov_sub)

    out_dict = {
        "category": category,
        "seed": int(seed),
        "split_hash": split_hash,
        "config_constraints": {
            "max_accepted_defect_rate": max_acc_def,
            "min_rejected_precision": min_rej_prec,
            "embedding_cutoff_percentile": emb_pct,
        },
        "calibrated_policies": {
            m: {
                "t_low": policies[m].t_low,
                "t_high": policies[m].t_high,
                "operating_threshold": policies[m].operating_threshold,
                "embedding_cutoff": policies[m].embedding_cutoff,
            }
            for m in methods
        },
        "clean_results": clean_results,
        "shift_results": shift_results,
    }

    per_out.parent.mkdir(parents=True, exist_ok=True)
    with open(per_out, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, indent=2)
    print(f"[OK] Saved {tag} triage results to: {per_out}")
    return out_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OmniInspect-AI triage and risk-coverage.")
    parser.add_argument("--categories", nargs="+", default=None, help="Categories to evaluate.")
    parser.add_argument("--category", default=None, help="Single category alias.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds to evaluate.")
    parser.add_argument("--input", default="results/feature_table.parquet", help="Fallback combined parquet.")
    parser.add_argument("--output-dir", default="results", help="Output directory.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip existing eval JSONs matching split hash.")
    args = parser.parse_args()

    with open(_REPO_ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.categories:
        categories = args.categories
    elif args.category:
        categories = [args.category]
    else:
        categories = cfg.get("dataset", {}).get("eval_categories", ["bottle", "hazelnut", "tile"])

    seeds = args.seeds or cfg.get("system", {}).get("seeds", [cfg["system"]["seed"]])
    res_dir = _REPO_ROOT / args.output_dir
    splits_dir = _REPO_ROOT / cfg.get("paths", {}).get("splits_dir", "splits")
    fallback_parquet = _REPO_ROOT / args.input

    runs: Dict[str, Any] = {}
    for cat in categories:
        for seed in seeds:
            tag = get_category_seed_tag(cat, seed)
            runs[tag] = evaluate_triage_combo(
                cat, seed, cfg, res_dir, splits_dir, fallback_parquet, skip_existing=args.skip_existing
            )

    agg_out = res_dir / "triage_eval.json"
    with open(agg_out, "w", encoding="utf-8") as f:
        json.dump({"runs": runs}, f, indent=2)
    print(f"\n[OK] Aggregated triage results saved to: {agg_out}\n")


if __name__ == "__main__":
    main()
