"""Evaluation and experiment runner module for OmniInspect-AI."""

from src.eval.latency import (
    benchmark_pipeline_latency,
    get_cpu_info,
    get_model_file_sizes,
    save_latency_results,
)
from src.eval.plotting import (
    generate_all_figures_and_tables,
    generate_results_tables,
    plot_ablation_bar_chart,
    plot_auroc_vs_severity,
    plot_fpr_vs_severity,
    plot_risk_coverage_curves,
)
from src.eval.runner import compute_bootstrap_metrics, run_experiment_suite

__all__ = [
    "compute_bootstrap_metrics",
    "run_experiment_suite",
    "plot_auroc_vs_severity",
    "plot_fpr_vs_severity",
    "plot_risk_coverage_curves",
    "plot_ablation_bar_chart",
    "generate_results_tables",
    "generate_all_figures_and_tables",
    "get_cpu_info",
    "get_model_file_sizes",
    "benchmark_pipeline_latency",
    "save_latency_results",
]
