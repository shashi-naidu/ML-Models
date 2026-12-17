"""End-to-end leak-free tabular benchmark, Optuna tuning, calibration, stacking, and SHAP."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from core.evaluation import (
    binary_confusion_summary,
    evaluate_classification_cv,
    find_optimal_threshold,
)
from core.explainability import compute_shap_summary
from core.preprocessing import audit_dataframe, build_tabular_preprocessor, stratified_or_group_split
from core.tuning import tune_sklearn_cv
from models.ensembles import build_oof_stacker, calibrate_classifier
from models.tabular import (
    TabularResidualMLPClassifier,
    build_tabular_baselines,
    build_tabular_gbdt_suite,
)


def _load_dataset(csv_path: str | None, target_col: str | None) -> tuple[pd.DataFrame, np.ndarray]:
    if csv_path is None:
        ds = load_breast_cancer(as_frame=True)
        return ds.data.copy(), ds.target.to_numpy()
    if target_col is None:
        raise ValueError("--target is required when providing --csv")
    df = pd.read_csv(csv_path).dropna(subset=[target_col])
    return df.drop(columns=[target_col]), df[target_col].to_numpy()


def run_tabular_pipeline(
    *,
    csv_path: str | None = None,
    target_col: str | None = None,
    n_tuning_trials: int = 12,
    include_deep_tabular: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run strict leak-free benchmarking, Optuna tuning, calibration, stacking, and SHAP."""
    X, y = _load_dataset(csv_path, target_col)
    audit = audit_dataframe(pd.concat([X, pd.Series(y, name="__target__")], axis=1), target_col="__target__")
    print(f"[Audit] rows={audit.n_rows}, features={len(X.columns)}, duplicates={audit.duplicate_rows}, missing_cols={len(audit.missing_counts)}")

    X_train, X_test, y_train, y_test = stratified_or_group_split(
        X, y, test_size=0.2, stratify=True, random_state=random_state
    )

    def make_pipe(est: Any) -> Pipeline:
        pre = build_tabular_preprocessor(
            numeric_cols=audit.numeric_cols,
            categorical_cols=audit.categorical_cols,
            scale_numeric=True,
        )
        return Pipeline([("prep", pre), ("model", est)])

    candidates: dict[str, Any] = {}
    for name, est in build_tabular_baselines("classification", random_state=random_state).items():
        candidates[name] = make_pipe(est)
    for name, est in build_tabular_gbdt_suite("classification", n_estimators=200, random_state=random_state).items():
        candidates[name] = make_pipe(est)
    if include_deep_tabular:
        candidates["residual_mlp"] = make_pipe(
            TabularResidualMLPClassifier(hidden_dim=64, n_blocks=2, epochs=25, random_state=random_state)
        )

    stacker_members = [
        ("linear", candidates["linear_baseline"]),
        ("xgb", candidates["xgboost"]),
        ("lgbm", candidates["lightgbm"]),
        ("hgb", candidates["hist_gbm"]),
    ]
    candidates["oof_stacker"] = build_oof_stacker(stacker_members, task="classification", n_splits=5)

    cv_summary, oof_probs = evaluate_classification_cv(candidates, X_train, y_train, n_splits=5, n_bootstrap=200)
    print("\n=== Cross-Validation Leaderboard (Train Split Only) ===")
    print(cv_summary.to_string(index=False))

    # Optuna Bayesian tuning on LightGBM strictly inside training CV
    def lgbm_trial_builder(trial: Any) -> Pipeline:
        est = LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 350),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 30),
            verbose=-1,
            random_state=random_state,
            n_jobs=1,
        )
        return make_pipe(est)

    best_params, best_cv_auc, _ = tune_sklearn_cv(
        lgbm_trial_builder, X_train, y_train, scoring="roc_auc", n_trials=n_tuning_trials, n_splits=5
    )
    print(f"\n[Optuna] Best LightGBM CV ROC-AUC={best_cv_auc:.4f} params={best_params}")

    tuned_lgbm = make_pipe(LGBMClassifier(**best_params, verbose=-1, random_state=random_state, n_jobs=1))
    calibrated_model = calibrate_classifier(tuned_lgbm, method="sigmoid", cv=5)
    calibrated_model.fit(X_train, y_train)

    # Fit stacker on training split and evaluate on untouched test split
    best_stacker = candidates["oof_stacker"]
    best_stacker.fit(X_train, y_train)

    opt_thresh, _ = find_optimal_threshold(y_train, oof_probs["oof_stacker"][:, 1])
    test_probs_stacker = best_stacker.predict_proba(X_test)[:, 1]
    test_probs_cal = calibrated_model.predict_proba(X_test)[:, 1]

    test_preds = (test_probs_stacker >= opt_thresh).astype(int)
    print("\n=== Untouched Hold-Out Test Metrics ===")
    print(f"Stacker ROC-AUC={roc_auc_score(y_test, test_probs_stacker):.4f}, PR-AUC={average_precision_score(y_test, test_probs_stacker):.4f}, F1@{opt_thresh:.2f}={f1_score(y_test, test_preds):.4f}")
    print(f"Calibrated Tuned LGBM ROC-AUC={roc_auc_score(y_test, test_probs_cal):.4f}, Confusion={binary_confusion_summary(y_test, test_preds)}")

    tuned_lgbm.fit(X_train, y_train)
    shap_df = compute_shap_summary(tuned_lgbm, X_test, max_samples=100)
    print("\n=== Top 8 SHAP Drivers (Tuned LightGBM) ===")
    print(shap_df.head(8).to_string(index=False))

    return {
        "cv_summary": cv_summary,
        "best_lgbm_params": best_params,
        "test_roc_auc_stacker": float(roc_auc_score(y_test, test_probs_stacker)),
        "test_roc_auc_calibrated_lgbm": float(roc_auc_score(y_test, test_probs_cal)),
        "opt_threshold": float(opt_thresh),
        "shap_top": shap_df.head(8),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free tabular ML benchmark & optimization.")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV dataset path")
    parser.add_argument("--target", type=str, default=None, help="Target column name for CSV")
    parser.add_argument("--trials", type=int, default=12, help="Number of Optuna tuning trials")
    parser.add_argument("--no-deep", action="store_true", help="Skip Keras Residual MLP")
    args = parser.parse_args()

    run_tabular_pipeline(
        csv_path=args.csv,
        target_col=args.target,
        n_tuning_trials=args.trials,
        include_deep_tabular=not args.no_deep,
    )


if __name__ == "__main__":
    main()
