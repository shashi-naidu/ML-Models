"""Gradient Boosted Decision Trees and baseline builders for tabular data."""

from __future__ import annotations

import importlib.util
from typing import Any, Literal

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor

TaskType = Literal["classification", "regression"]


def build_tabular_baselines(task: TaskType, *, random_state: int = 42) -> dict[str, Any]:
    """Return naive and linear baseline estimators for disciplined benchmarking."""
    if task == "classification":
        return {
            "naive_baseline": DummyClassifier(strategy="most_frequent"),
            "linear_baseline": LogisticRegression(max_iter=1000, random_state=random_state),
        }
    return {
        "naive_baseline": DummyRegressor(strategy="mean"),
        "linear_baseline": Ridge(alpha=1.0),
    }


def build_tabular_gbdt_suite(
    task: TaskType,
    *,
    random_state: int = 42,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    include_optional_catboost: bool = True,
) -> dict[str, Any]:
    """Construct top-performing GBDT estimators uniformly for classification or regression."""
    common_tree_params = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "random_state": random_state,
    }

    if task == "classification":
        suite: dict[str, Any] = {
            "xgboost": XGBClassifier(
                **common_tree_params,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                n_jobs=1,
            ),
            "lightgbm": LGBMClassifier(
                **common_tree_params,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                verbose=-1,
                n_jobs=1,
            ),
            "hist_gbm": HistGradientBoostingClassifier(
                max_iter=n_estimators,
                learning_rate=learning_rate,
                max_leaf_nodes=31,
                random_state=random_state,
            ),
        }
    else:
        suite = {
            "xgboost": XGBRegressor(
                **common_tree_params,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=1,
            ),
            "lightgbm": LGBMRegressor(
                **common_tree_params,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                verbose=-1,
                n_jobs=1,
            ),
            "hist_gbm": HistGradientBoostingRegressor(
                max_iter=n_estimators,
                learning_rate=learning_rate,
                max_leaf_nodes=31,
                random_state=random_state,
            ),
        }

    if include_optional_catboost and importlib.util.find_spec("catboost") is not None:
        from catboost import CatBoostClassifier, CatBoostRegressor

        cb_cls = CatBoostClassifier if task == "classification" else CatBoostRegressor
        suite["catboost"] = cb_cls(
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=6,
            random_seed=random_state,
            verbose=0,
        )

    return suite
