"""Time-series forecasting architectures: causal lag GBDTs, Prophet, and Patch-Attention."""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


def create_causal_time_features(
    df: pd.DataFrame,
    *,
    time_col: str,
    target_col: str,
    lags: Sequence[int] = (1, 2, 3, 7, 14),
    rolling_windows: Sequence[int] = (7, 14),
) -> pd.DataFrame:
    """Engineer strictly causal lag, rolling, and calendar features (zero future leakage)."""
    out = df.sort_values(time_col).reset_index(drop=True).copy()
    dt = pd.to_datetime(out[time_col])

    out["dow"] = dt.dt.dayofweek
    out["dom"] = dt.dt.day
    out["month"] = dt.dt.month
    out["dow_sin"] = np.sin(2.0 * np.pi * out["dow"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dow"] / 7.0)

    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)

    # Shift by 1 before rolling so current target t is never included in features predicting t
    shifted = out[target_col].shift(1)
    for window in rolling_windows:
        out[f"roll_mean_{window}"] = shifted.rolling(window=window, min_periods=1).mean()
        out[f"roll_std_{window}"] = shifted.rolling(window=window, min_periods=2).std().fillna(0.0)

    return out


def build_lagged_gbdt_forecasters(*, random_state: int = 42) -> dict[str, Any]:
    """Build LightGBM and XGBoost regressors configured for causal tabular time-series features."""
    return {
        "lightgbm_lagged": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            verbose=-1,
            random_state=random_state,
            n_jobs=1,
        ),
        "xgboost_lagged": XGBRegressor(
            n_estimators=300,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=1,
        ),
    }


class ProphetForecaster:
    """Thin wrapper around Prophet matching fit/predict conventions for trend + seasonality."""

    def __init__(
        self,
        *,
        yearly_seasonality: bool | str = "auto",
        weekly_seasonality: bool | str = "auto",
        daily_seasonality: bool | str = False,
        changepoint_prior_scale: float = 0.05,
    ) -> None:
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.model_: Any = None

    def fit(self, timestamps: pd.Series, targets: pd.Series | np.ndarray) -> ProphetForecaster:
        from prophet import Prophet

        frame = pd.DataFrame({"ds": pd.to_datetime(timestamps), "y": np.asarray(targets, dtype=float)})
        self.model_ = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
        )
        self.model_.fit(frame)
        return self

    def predict(self, timestamps: pd.Series) -> np.ndarray:
        future = pd.DataFrame({"ds": pd.to_datetime(timestamps)})
        forecast = self.model_.predict(future)
        return forecast["yhat"].to_numpy(dtype=float)


def build_keras_patch_attention_forecaster(
    lookback: int,
    *,
    num_features: int = 1,
    patch_len: int = 4,
    horizon: int = 1,
    embed_dim: int = 64,
    num_heads: int = 4,
    dropout: float = 0.1,
    learning_rate: float = 1e-3,
) -> Any:
    """Build a PatchTST-inspired Keras 3 forecaster slicing sequences into sub-series patches."""
    if lookback % patch_len != 0:
        raise ValueError(f"lookback ({lookback}) must be divisible by patch_len ({patch_len})")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    from keras import layers, ops

    n_patches = lookback // patch_len
    inputs = keras.Input(shape=(lookback, num_features))
    # Group consecutive timesteps into temporal patches for local + global attention
    patches = layers.Reshape((n_patches, patch_len * num_features))(inputs)
    x = layers.Dense(embed_dim)(patches)

    pos_ids = ops.arange(start=0, stop=n_patches, step=1)
    x = x + layers.Embedding(input_dim=n_patches, output_dim=embed_dim)(pos_ids)

    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(attn))
    ff = layers.Dense(embed_dim * 2, activation="gelu")(x)
    ff = layers.Dense(embed_dim)(layers.Dropout(dropout)(ff))
    x = layers.LayerNormalization(epsilon=1e-6)(x + ff)

    x = layers.Flatten()(x)
    outputs = layers.Dense(horizon)(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_chronos_pipeline_or_raise(model_id: str = "amazon/chronos-t5-small") -> Any:
    """Load Amazon Chronos foundation forecasting model if optional packages are installed."""
    try:
        from chronos import ChronosPipeline
    except ImportError as exc:
        raise ImportError(
            "Chronos forecasting requires: pip install chronos-forecasting torch"
        ) from exc

    return ChronosPipeline.from_pretrained(model_id)
