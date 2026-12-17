"""Cross-validation evaluation, bootstrap confidence intervals, and threshold optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    random_state: int = 42,
) -> BootstrapCI:
    """Compute a 95% (or 1 - alpha) bootstrap confidence interval for any metric."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    n = len(y_true_arr)
    rng = np.random.default_rng(random_state)

    scores: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            scores.append(float(metric_fn(y_true_arr[idx], y_pred_arr[idx])))
        except ValueError:
            # Skip degenerate bootstrap resamples missing a class in binary metrics
            continue

    if not scores:
        point = float(metric_fn(y_true_arr, y_pred_arr))
        return BootstrapCI(mean=point, ci_low=point, ci_high=point)

    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    return BootstrapCI(
        mean=float(np.mean(scores)),
        ci_low=float(np.percentile(scores, low_pct)),
        ci_high=float(np.percentile(scores, high_pct)),
    )


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Search probability thresholds on out-of-fold predictions to maximize a target metric."""
    if metric_fn is None:
        metric_fn = lambda yt, yp: float(f1_score(yt, yp, zero_division=0))
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)

    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    best_thresh = 0.5
    best_score = -np.inf

    for thresh in grid:
        preds = (y_prob_arr >= thresh).astype(int)
        score = float(metric_fn(y_true_arr, preds))
        if score > best_score:
            best_score = score
            best_thresh = float(thresh)

    return best_thresh, best_score


def evaluate_classification_cv(
    models: dict[str, Any],
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray | pd.Series,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    n_bootstrap: int = 300,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate classification models using identical StratifiedKFold out-of-fold predictions."""
    y_arr = np.asarray(y)
    n_classes = len(np.unique(y_arr))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rows: list[dict[str, Any]] = []
    oof_probs: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        est = clone(estimator)
        if hasattr(est, "predict_proba"):
            probs = cross_val_predict(est, X, y_arr, cv=cv, method="predict_proba")
        else:
            preds = cross_val_predict(est, X, y_arr, cv=cv, method="predict")
            probs = np.eye(n_classes)[preds.astype(int)]

        oof_probs[name] = probs
        pred_labels = np.argmax(probs, axis=1)

        row: dict[str, Any] = {
            "model": name,
            "accuracy": float(accuracy_score(y_arr, pred_labels)),
            "balanced_accuracy": float(balanced_accuracy_score(y_arr, pred_labels)),
            "f1_macro": float(f1_score(y_arr, pred_labels, average="macro", zero_division=0)),
        }

        if n_classes == 2:
            pos_probs = probs[:, 1]
            roc_ci = bootstrap_metric_ci(y_arr, pos_probs, roc_auc_score, n_bootstrap=n_bootstrap)
            opt_t, opt_f1 = find_optimal_threshold(y_arr, pos_probs)
            row.update({
                "roc_auc": float(roc_auc_score(y_arr, pos_probs)),
                "roc_auc_ci95": f"[{roc_ci.ci_low:.4f}, {roc_ci.ci_high:.4f}]",
                "pr_auc": float(average_precision_score(y_arr, pos_probs)),
                "brier": float(brier_score_loss(y_arr, pos_probs)),
                "opt_threshold": round(opt_t, 3),
                "f1_at_opt_t": float(opt_f1),
            })
        else:
            row["roc_auc_ovr"] = float(roc_auc_score(y_arr, probs, multi_class="ovr"))

        rows.append(row)

    sort_col = "roc_auc" if n_classes == 2 else "f1_macro"
    summary = pd.DataFrame(rows).sort_values(sort_col, ascending=False).reset_index(drop=True)
    return summary, oof_probs


def evaluate_regression_cv(
    models: dict[str, Any],
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray | pd.Series,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    n_bootstrap: int = 300,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate regression models using identical KFold out-of-fold predictions."""
    y_arr = np.asarray(y, dtype=float)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rows: list[dict[str, Any]] = []
    oof_preds: dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        preds = cross_val_predict(clone(estimator), X, y_arr, cv=cv, method="predict")
        oof_preds[name] = preds

        rmse_ci = bootstrap_metric_ci(
            y_arr, preds, root_mean_squared_error, n_bootstrap=n_bootstrap
        )
        rows.append({
            "model": name,
            "rmse": float(root_mean_squared_error(y_arr, preds)),
            "rmse_ci95": f"[{rmse_ci.ci_low:.4f}, {rmse_ci.ci_high:.4f}]",
            "mae": float(mean_absolute_error(y_arr, preds)),
            "r2": float(r2_score(y_arr, preds)),
        })

    summary = pd.DataFrame(rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    return summary, oof_preds


def slice_error_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slice_series: pd.Series,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
) -> pd.DataFrame:
    """Compute evaluation metrics across subpopulations to detect uneven failure modes."""
    records: list[dict[str, Any]] = []
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    # Reset index so groupby yields positional offsets aligned with numpy arrays
    slice_reset = pd.Series(slice_series).reset_index(drop=True)

    for slice_val, idx in slice_reset.groupby(slice_reset).groups.items():
        pos = np.asarray(list(idx))
        records.append({
            "slice": slice_val,
            "count": int(len(pos)),
            "metric": float(metric_fn(y_true_arr[pos], y_pred_arr[pos])),
        })
    return pd.DataFrame(records).sort_values("count", ascending=False).reset_index(drop=True)


def binary_confusion_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Return structured TN/FP/FN/TP counts for binary classification."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
