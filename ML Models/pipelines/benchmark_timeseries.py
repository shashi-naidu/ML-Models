"""End-to-end chronological time-series forecasting benchmark."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from core.preprocessing import chronological_split
from models.time_series import (
    ProphetForecaster,
    build_lagged_gbdt_forecasters,
    create_causal_time_features,
)


def _generate_synthetic_series(n_days: int = 365, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    signal = (
        100.0
        + 0.08 * t
        + 12.0 * np.sin(2.0 * np.pi * t / 7.0)
        + 8.0 * np.cos(2.0 * np.pi * t / 30.0)
        + rng.normal(0.0, 2.5, size=n_days)
    )
    return pd.DataFrame({"date": dates, "y": signal})


def run_timeseries_pipeline(
    *,
    csv_path: str | None = None,
    time_col: str = "date",
    target_col: str = "y",
) -> pd.DataFrame:
    """Benchmark seasonal naive, lagged LightGBM/XGBoost, and Prophet on chronological splits."""
    if csv_path is not None:
        raw = pd.read_csv(csv_path)
    else:
        raw = _generate_synthetic_series()

    feat_df = create_causal_time_features(raw, time_col=time_col, target_col=target_col).dropna().reset_index(drop=True)
    train_df, val_df, test_df = chronological_split(feat_df, time_col=time_col, val_fraction=0.15, test_fraction=0.15)
    feature_cols = [c for c in feat_df.columns if c not in {time_col, target_col}]

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    y_test = test_df[target_col].to_numpy(dtype=float)

    results: list[dict[str, Any]] = []

    # 1. Seasonal Naive baseline (lag_7)
    naive_pred = test_df["lag_7"].to_numpy(dtype=float)
    results.append({
        "model": "seasonal_naive_lag7",
        "test_rmse": float(root_mean_squared_error(y_test, naive_pred)),
        "test_mae": float(mean_absolute_error(y_test, naive_pred)),
    })

    # 2. Lagged GBDT forecasters (LightGBM + XGBoost)
    for name, model in build_lagged_gbdt_forecasters().items():
        model.fit(train_val_df[feature_cols], train_val_df[target_col])
        preds = model.predict(test_df[feature_cols])
        results.append({
            "model": name,
            "test_rmse": float(root_mean_squared_error(y_test, preds)),
            "test_mae": float(mean_absolute_error(y_test, preds)),
        })

    # 3. Prophet decomposable trend + seasonality forecaster
    prophet = ProphetForecaster(yearly_seasonality=False, weekly_seasonality=True)
    prophet.fit(train_val_df[time_col], train_val_df[target_col])
    prophet_preds = prophet.predict(test_df[time_col])
    results.append({
        "model": "prophet",
        "test_rmse": float(root_mean_squared_error(y_test, prophet_preds)),
        "test_mae": float(mean_absolute_error(y_test, prophet_preds)),
    })

    summary = pd.DataFrame(results).sort_values("test_rmse").reset_index(drop=True)
    print("\n=== Chronological Hold-Out Test Forecast Comparison ===")
    print(summary.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chronological time-series forecasting benchmark.")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV path")
    parser.add_argument("--time-col", type=str, default="date", help="Timestamp column name")
    parser.add_argument("--target-col", type=str, default="y", help="Target column name")
    args = parser.parse_args()
    run_timeseries_pipeline(csv_path=args.csv, time_col=args.time_col, target_col=args.target_col)


if __name__ == "__main__":
    main()
