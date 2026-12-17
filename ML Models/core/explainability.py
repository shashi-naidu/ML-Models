"""Model explainability helpers using permutation importance and SHAP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def compute_permutation_importance(
    fitted_model: Any,
    X_val: pd.DataFrame | np.ndarray,
    y_val: np.ndarray | pd.Series,
    *,
    scoring: str | None = None,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Rank features by out-of-sample permutation importance."""
    result = permutation_importance(
        fitted_model,
        X_val,
        y_val,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    feature_names = (
        list(X_val.columns)
        if isinstance(X_val, pd.DataFrame)
        else [f"f_{i}" for i in range(X_val.shape[1])]
    )
    return (
        pd.DataFrame({
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def compute_shap_summary(
    fitted_pipeline_or_model: Any,
    X_sample: pd.DataFrame | np.ndarray,
    *,
    max_samples: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute mean absolute SHAP attribution per transformed feature.

    Supports both raw estimators and sklearn Pipelines ending in a model step.
    """
    import shap

    rng = np.random.default_rng(random_state)
    if len(X_sample) > max_samples:
        idx = rng.choice(len(X_sample), size=max_samples, replace=False)
        X_sub = X_sample.iloc[idx] if isinstance(X_sample, pd.DataFrame) else X_sample[idx]
    else:
        X_sub = X_sample

    if hasattr(fitted_pipeline_or_model, "steps"):
        preprocessor = fitted_pipeline_or_model[:-1]
        model = fitted_pipeline_or_model[-1]
        X_transformed = preprocessor.transform(X_sub)
        if hasattr(preprocessor, "get_feature_names_out"):
            feature_names = list(preprocessor.get_feature_names_out())
        else:
            feature_names = [f"f_{i}" for i in range(X_transformed.shape[1])]
    else:
        model = fitted_pipeline_or_model
        X_transformed = np.asarray(X_sub)
        feature_names = (
            list(X_sub.columns)
            if isinstance(X_sub, pd.DataFrame)
            else [f"f_{i}" for i in range(X_transformed.shape[1])]
        )

    try:
        # Exact TreeSHAP avoids background-sample mismatch on boosted trees
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_transformed, check_additivity=False).values
    except Exception:
        explainer = shap.Explainer(model, X_transformed)
        shap_values = explainer(X_transformed).values
    if shap_values.ndim == 3:
        # Multiclass SHAP has shape (n_samples, n_features, n_classes)
        mean_abs = np.mean(np.abs(shap_values), axis=(0, 2))
    else:
        mean_abs = np.mean(np.abs(shap_values), axis=0)

    return (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
