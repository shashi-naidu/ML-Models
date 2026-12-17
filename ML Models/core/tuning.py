"""Optuna Bayesian hyperparameter optimization strictly inside CV folds."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score


def tune_sklearn_cv(
    build_estimator_fn: Callable[[optuna.Trial], Any],
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray | pd.Series,
    *,
    scoring: str = "roc_auc",
    direction: str = "maximize",
    task: str = "classification",
    n_trials: int = 25,
    n_splits: int = 5,
    random_state: int = 42,
    timeout: int | None = None,
) -> tuple[dict[str, Any], float, optuna.Study]:
    """Tune any sklearn-compatible Pipeline or estimator via leak-free cross-validation."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_arr = np.asarray(y)
    if task == "classification":
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        estimator = clone(build_estimator_fn(trial))
        scores = cross_val_score(estimator, X, y_arr, cv=cv, scoring=scoring, n_jobs=1)
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction=direction, sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value), study
