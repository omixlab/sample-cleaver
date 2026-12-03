"""
cleaver.evaluation
==================
Stage 3 (Validation, Explainability & Benchmarking) for Cleaver v3.0.
"""

from .stats_utils import compute_cld_from_p_matrix, compare_groups_with_cld
from .validator import (
    compute_regression_metrics,
    run_external_holdout_evaluation,
    run_grouped_nested_cv,
    run_strict_40pct_group_cv,
    run_random_cv_reference,
    run_y_randomization_bootstrapped,
    run_full_validation_suite,
)
from .benchmark import (
    CANONICAL_BENCHMARK_PEPTIDES,
    PUBLISHED_TOOLS_COMPARISON,
    run_head_to_head_benchmark,
    run_cleavage_and_throughput_benchmark,
    run_full_benchmark_suite,
)
from .explain import compute_peptide_shap, render_peptide_explanation_figure
from .plots import generate_validation_and_benchmark_plots

__all__ = [
    "compute_cld_from_p_matrix",
    "compare_groups_with_cld",
    "compute_regression_metrics",
    "run_external_holdout_evaluation",
    "run_grouped_nested_cv",
    "run_strict_40pct_group_cv",
    "run_random_cv_reference",
    "run_y_randomization_bootstrapped",
    "run_full_validation_suite",
    "CANONICAL_BENCHMARK_PEPTIDES",
    "PUBLISHED_TOOLS_COMPARISON",
    "run_head_to_head_benchmark",
    "run_cleavage_and_throughput_benchmark",
    "run_full_benchmark_suite",
    "compute_peptide_shap",
    "render_peptide_explanation_figure",
    "generate_validation_and_benchmark_plots",
]
