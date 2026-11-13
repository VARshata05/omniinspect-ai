"""Tests for Summary Markdown Auto-generation (Prompt 11)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.eval.summary import generate_summary_markdown

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_generate_summary_markdown(tmp_path: Path):
    """Verify that results/summary.md is generated cleanly from existing CSVs."""
    results_dir = _REPO_ROOT / "results"
    metrics_csv = results_dir / "benchmark_metrics.csv"
    if not metrics_csv.exists():
        pytest.skip("benchmark_metrics.csv not found (run scripts/run_all.py first)")
    output_file = tmp_path / "test_summary.md"

    out_p = generate_summary_markdown(results_dir=results_dir, output_path=output_file)

    assert out_p.exists()
    content = out_p.read_text(encoding="utf-8")

    assert "# OmniInspect-AI: Empirical Benchmark Summary" in content
    assert "System & Hardware Specifications" in content
    assert "Multi-Branch & Multimodal Fusion Benchmark" in content
    assert "Condition Feature Ablation Analysis" in content
    assert "CPU Execution Latency & Storage Footprint" in content
    assert "Triage Engine & Selective Classification" in content
    assert "Artifact Verification & Reproducibility" in content

