"""Core utilities for leak-free preprocessing, evaluation, tuning, and explainability."""

from core.evaluation import (
    bootstrap_metric_ci,
    evaluate_classification_cv,
    evaluate_regression_cv,
    find_optimal_threshold,
)
from core.explainability import compute_permutation_importance, compute_shap_summary
from core.preprocessing import (
    audit_dataframe,
    build_tabular_preprocessor,
    chronological_split,
    stratified_or_group_split,
)
from core.tuning import tune_sklearn_cv

__all__ = [
    "audit_dataframe",
    "bootstrap_metric_ci",
    "build_tabular_preprocessor",
    "chronological_split",
    "compute_permutation_importance",
    "compute_shap_summary",
    "evaluate_classification_cv",
    "evaluate_regression_cv",
    "find_optimal_threshold",
    "stratified_or_group_split",
    "tune_sklearn_cv",
]
