"""Tests for OmniInspect-AI experiment runner and figure generator (Prompt 8).

Acceptance Criterion:
- Deleting figures and rerunning one script regenerates them strictly from CSVs alone.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.eval import (
    compute_bootstrap_metrics,
    generate_all_figures_and_tables,
)


# ---------------------------------------------------------------------------
# Unit Tests: Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

class TestBootstrapMetrics:
    def test_bootstrap_bounds_validity(self):
        rng = np.random.default_rng(42)
        y_true = np.array([0] * 12 + [1] * 12)
        scores = rng.uniform(0.0, 1.0, size=24).astype(np.float32)

        res = compute_bootstrap_metrics(y_true, scores, tau=0.5, n_bootstraps=200, seed=42)

        # Expected keys
        expected_keys = {
            "auroc_mean",
            "auroc_ci_low",
            "auroc_ci_high",
            "fpr_mean",
            "fpr_ci_low",
            "fpr_ci_high",
            "f1_mean",
            "f1_ci_low",
            "f1_ci_high",
            "precision",
            "recall",
            "threshold",
        }
        assert set(res.keys()) == expected_keys

        # Bounds validity
        assert 0.0 <= res["auroc_ci_low"] <= res["auroc_ci_high"] <= 1.0
        assert 0.0 <= res["fpr_ci_low"] <= res["fpr_ci_high"] <= 1.0
        assert 0.0 <= res["f1_ci_low"] <= res["f1_ci_high"] <= 1.0

        # Mean is within or near the empirical CI bounds
        assert res["auroc_ci_low"] <= res["auroc_mean"] + 1e-4
        assert res["auroc_mean"] - 1e-4 <= res["auroc_ci_high"]


# ---------------------------------------------------------------------------
# ACCEPTANCE TEST: Deleting figures and rerunning regenerates them
# ---------------------------------------------------------------------------

class TestAcceptanceFigureRegeneration:
    """Acceptance: deleting figures and rerunning one script regenerates them."""

    def test_deleting_and_regenerating_from_csvs_alone(self, tmp_path: Path):
        results_dir = _REPO_ROOT / "results"
        metrics_csv = results_dir / "benchmark_metrics.csv"
        rc_csv = results_dir / "risk_coverage.csv"
        ablation_csv = results_dir / "ablation.csv"

        if not metrics_csv.exists() or not rc_csv.exists() or not ablation_csv.exists():
            pytest.skip("Results CSVs not yet generated — run scripts/run_all.py first.")

        # Copy real CSVs to isolated tmp_path so real results/ is never deleted or modified
        import shutil
        for csv_p in [metrics_csv, rc_csv, ablation_csv]:
            shutil.copy2(csv_p, tmp_path / csv_p.name)

        fig_dir = tmp_path / "figures"
        table_dir = tmp_path / "tables"

        # 1. Initial generation into tmp_path
        generate_all_figures_and_tables(tmp_path)

        target_figures = [
            fig_dir / "auroc_vs_severity.png",
            fig_dir / "fpr_vs_severity.png",
            fig_dir / "risk_coverage_curves.png",
            fig_dir / "ablation_condition_features.png",
        ]
        target_tables = [
            table_dir / "benchmark_summary.md",
            table_dir / "benchmark_summary.tex",
        ]

        for p in target_figures + target_tables:
            assert p.exists(), f"Initial generation failed for {p}!"

        # 2. Delete all generated figures and tables in tmp_path
        for f in fig_dir.glob("*.png"):
            f.unlink()
        for t in table_dir.glob("*.*"):
            t.unlink()

        for p in target_figures + target_tables:
            assert not p.exists(), f"Failed to delete {p} in tmp_path before regeneration test!"

        # 3. Rerun figure generator script strictly from the CSVs alone in tmp_path
        artifacts = generate_all_figures_and_tables(tmp_path)

        # 4. Assert all figures and tables exist in tmp_path and are non-empty
        for p in target_figures:
            assert p.exists(), f"Figure {p.name} was not regenerated!"
            assert p.stat().st_size > 1024, f"Figure {p.name} is empty or corrupted!"

        for t in target_tables:
            assert t.exists(), f"Table {t.name} was not regenerated!"
            assert t.stat().st_size > 50, f"Table {t.name} is empty!"


# ---------------------------------------------------------------------------
# Unit Tests: CSV Schemas
# ---------------------------------------------------------------------------

class TestCSVSchemas:
    def test_csv_schemas_if_exist(self):
        results_dir = _REPO_ROOT / "results"
        metrics_csv = results_dir / "benchmark_metrics.csv"
        rc_csv = results_dir / "risk_coverage.csv"
        ablation_csv = results_dir / "ablation.csv"

        if not metrics_csv.exists():
            pytest.skip("benchmark_metrics.csv not yet generated.")

        # Verify benchmark_metrics.csv
        df_m = pd.read_csv(metrics_csv)
        expected_m_cols = {
            "category", "seed", "method", "shift_name", "shift_level",
            "auroc_mean", "auroc_ci_low", "auroc_ci_high",
            "fpr_mean", "fpr_ci_low", "fpr_ci_high",
            "f1_mean", "f1_ci_low", "f1_ci_high",
            "precision", "recall", "threshold",
        }
        assert expected_m_cols.issubset(set(df_m.columns))
        assert len(df_m) > 0

        # Verify risk_coverage.csv
        df_rc = pd.read_csv(rc_csv)
        expected_rc_cols = {"category", "seed", "method", "shift_name", "shift_level", "coverage", "risk"}
        assert expected_rc_cols.issubset(set(df_rc.columns))
        assert len(df_rc) > 0

        # Verify ablation.csv
        df_ab = pd.read_csv(ablation_csv)
        expected_ab_cols = {"category", "seed", "variant", "shift_name", "shift_level", "auroc", "f1", "aurc"}
        assert expected_ab_cols.issubset(set(df_ab.columns))
        assert len(df_ab) > 0

