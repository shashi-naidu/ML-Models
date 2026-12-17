"""Leak-free preprocessing and dataset auditing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


@dataclass(frozen=True)
class DataAuditReport:
    """Summary of schema, missingness, duplicates, and inferred column types."""

    n_rows: int
    n_cols: int
    duplicate_rows: int
    missing_counts: dict[str, int]
    numeric_cols: list[str]
    categorical_cols: list[str]


def audit_dataframe(
    df: pd.DataFrame,
    target_col: str | None = None,
    drop_cols: Sequence[str] = (),
) -> DataAuditReport:
    """Inspect dataset dimensions, missing values, duplicates, and feature types."""
    excluded = set(drop_cols)
    if target_col is not None:
        excluded.add(target_col)

    feature_df = df.drop(columns=[c for c in excluded if c in df.columns])
    missing = df.isna().sum()
    missing_counts = {col: int(cnt) for col, cnt in missing.items() if cnt > 0}

    numeric_cols = feature_df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]

    return DataAuditReport(
        n_rows=int(len(df)),
        n_cols=int(df.shape[1]),
        duplicate_rows=int(df.duplicated().sum()),
        missing_counts=missing_counts,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )


def build_tabular_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str] = (),
    ordinal_cols: Sequence[str] = (),
    ordinal_categories: Sequence[Sequence[str]] | None = None,
    *,
    scale_numeric: bool = True,
    max_ohe_categories: int = 30,
    add_missing_indicator: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer safe to place inside CV pipelines.

    Fitting happens strictly inside each training fold to prevent data leakage.
    """
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=add_missing_indicator)),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), list(numeric_cols)))

    if ordinal_cols:
        ord_encoder = OrdinalEncoder(
            categories=ordinal_categories if ordinal_categories is not None else "auto",
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        ord_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", ord_encoder),
        ])
        transformers.append(("ord", ord_pipe, list(ordinal_cols)))

    if categorical_cols:
        ohe_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=max_ohe_categories,
                    sparse_output=False,
                ),
            ),
        ])
        transformers.append(("cat", ohe_pipe, list(categorical_cols)))

    ct = ColumnTransformer(
        transformers=transformers, remainder="drop", verbose_feature_names_out=False
    )
    return ct.set_output(transform="pandas")


def stratified_or_group_split(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    test_size: float = 0.2,
    groups: pd.Series | np.ndarray | None = None,
    stratify: bool = True,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split features and targets before preprocessing using group or stratified splitting."""
    y_arr = np.asarray(y)
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y_arr, groups=groups))
        return X.iloc[train_idx].copy(), X.iloc[test_idx].copy(), y_arr[train_idx], y_arr[test_idx]

    stratify_arr = y_arr if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_arr, test_size=test_size, stratify=stratify_arr, random_state=random_state
    )
    return X_train.copy(), X_test.copy(), y_train, y_test


def chronological_split(
    df: pd.DataFrame,
    time_col: str,
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by timestamp and create non-overlapping chronological train/val/test partitions."""
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be strictly less than 1.0")

    ordered = df.sort_values(time_col).reset_index(drop=True)
    n = len(ordered)
    test_start = int(n * (1.0 - test_fraction))
    val_start = int(n * (1.0 - test_fraction - val_fraction))

    return (
        ordered.iloc[:val_start].copy(),
        ordered.iloc[val_start:test_start].copy(),
        ordered.iloc[test_start:].copy(),
    )
