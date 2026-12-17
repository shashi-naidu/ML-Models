"""Ensemble utilities: out-of-fold stacking, weighted blending, calibration, threshold tuning."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold


def build_oof_stacker(
    estimators: list[tuple[str, Any]],
    *,
    task: Literal["classification", "regression"] = "classification",
    n_splits: int = 5,
    random_state: int = 42,
) -> StackingClassifier | StackingRegressor:
    """Build an out-of-fold Stacking ensemble with a regularized linear meta-learner."""
    if task == "classification":
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
            cv=cv,
            stack_method="predict_proba",
            n_jobs=1,
        )

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=cv,
        n_jobs=1,
    )


def blend_predictions(
    oof_predictions: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute a normalized weighted blend across diverse model prediction arrays."""
    if not oof_predictions:
        raise ValueError("oof_predictions cannot be empty")

    names = list(oof_predictions.keys())
    if weights is None:
        w = np.full(len(names), 1.0 / len(names), dtype=float)
    else:
        raw = np.array([weights.get(name, 0.0) for name in names], dtype=float)
        total = raw.sum()
        if total <= 0:
            raise ValueError("Sum of blend weights must be positive")
        w = raw / total

    blended = np.zeros_like(np.asarray(oof_predictions[names[0]], dtype=float))
    for weight, name in zip(w, names):
        blended += weight * np.asarray(oof_predictions[name], dtype=float)
    return blended


def calibrate_classifier(
    estimator: Any,
    *,
    method: Literal["sigmoid", "isotonic"] = "sigmoid",
    cv: int = 5,
) -> CalibratedClassifierCV:
    """Wrap any probabilistic classifier with Platt scaling ('sigmoid') or isotonic calibration."""
    return CalibratedClassifierCV(estimator=estimator, method=method, cv=cv)
