"""Deep tabular architectures (Keras Residual MLP) and optional TabPFN adapter."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def _build_residual_tabular_network(
    input_dim: int,
    output_dim: int,
    *,
    task: str,
    hidden_dim: int = 128,
    n_blocks: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> Any:
    """Build a Keras Tabular ResNet/MLP with LayerNorm, SiLU activations, and skip blocks."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    from keras import layers

    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dim, activation="silu")(inputs)
    x = layers.LayerNormalization()(x)

    for _ in range(n_blocks):
        residual = x
        h = layers.Dense(hidden_dim, activation="silu")(x)
        h = layers.Dropout(dropout)(h)
        h = layers.Dense(hidden_dim)(h)
        x = layers.LayerNormalization()(layers.Add()([residual, h]))

    if task == "classification":
        if output_dim == 2:
            outputs = layers.Dense(1, activation="sigmoid")(x)
            loss = "binary_crossentropy"
        else:
            outputs = layers.Dense(output_dim, activation="softmax")(x)
            loss = "sparse_categorical_crossentropy"
    else:
        outputs = layers.Dense(1)(x)
        loss = "mse"

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=loss,
    )
    return model


class _BaseTabularResidualMLP(BaseEstimator):
    """Shared scikit-learn compatible lifecycle for Keras Residual Tabular networks."""

    def __init__(
        self,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        epochs: int = 40,
        batch_size: int = 64,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def _fit_network(self, X: np.ndarray, y: np.ndarray, *, task: str, output_dim: int) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import keras

        keras.utils.set_random_seed(self.random_state)
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32 if task == "regression" or output_dim == 2 else np.int32)

        self.model_ = _build_residual_tabular_network(
            input_dim=X_arr.shape[1],
            output_dim=output_dim,
            task=task,
            hidden_dim=self.hidden_dim,
            n_blocks=self.n_blocks,
            dropout=self.dropout,
            learning_rate=self.learning_rate,
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
        self.model_.fit(
            X_arr,
            y_arr,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.15,
            callbacks=[early_stop],
            verbose=0,
        )


class TabularResidualMLPClassifier(ClassifierMixin, _BaseTabularResidualMLP):
    """Keras Residual Tabular MLP wrapped as a scikit-learn Classifier."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> TabularResidualMLPClassifier:
        y_arr = np.asarray(y)
        self.classes_, y_enc = np.unique(y_arr, return_inverse=True)
        self._fit_network(X, y_enc, task="classification", output_dim=len(self.classes_))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = self.model_.predict(np.asarray(X, dtype=np.float32), verbose=0)
        if len(self.classes_) == 2:
            pos = preds.reshape(-1, 1)
            return np.hstack([1.0 - pos, pos])
        return preds

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class TabularResidualMLPRegressor(RegressorMixin, _BaseTabularResidualMLP):
    """Keras Residual Tabular MLP wrapped as a scikit-learn Regressor."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> TabularResidualMLPRegressor:
        self._fit_network(X, y, task="regression", output_dim=1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(np.asarray(X, dtype=np.float32), verbose=0).reshape(-1)


def build_tabpfn_or_raise(task: str = "classification", **kwargs: Any) -> Any:
    """Instantiate TabPFN if installed, otherwise raise a clear installation guide."""
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
    except ImportError as exc:
        raise ImportError(
            "TabPFN is an optional extension. Install with: pip install tabpfn torch"
        ) from exc

    cls = TabPFNClassifier if task == "classification" else TabPFNRegressor
    return cls(**kwargs)
