"""Comprehensive verification suite for core utilities and all modality model builders."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from core.evaluation import (
    evaluate_classification_cv,
    evaluate_regression_cv,
    find_optimal_threshold,
    slice_error_report,
)
from core.explainability import compute_permutation_importance, compute_shap_summary
from core.preprocessing import (
    audit_dataframe,
    build_tabular_preprocessor,
    chronological_split,
    stratified_or_group_split,
)
from core.tuning import tune_sklearn_cv
from models import summarize_catalog
from models.ensembles import blend_predictions, build_oof_stacker, calibrate_classifier
from models.graphs import build_keras_graph_classifier, normalize_adjacency
from models.nlp_multimodal import build_keras_text_transformer, build_tfidf_text_suite
from models.tabular import (
    TabularResidualMLPClassifier,
    TabularResidualMLPRegressor,
    build_tabular_baselines,
    build_tabular_gbdt_suite,
)
from models.time_series import (
    ProphetForecaster,
    build_keras_patch_attention_forecaster,
    build_lagged_gbdt_forecasters,
    create_causal_time_features,
)
from models.vision import build_keras_vision_model


class TestCoreAndModels(unittest.TestCase):
    """Verify leak-free core pipelines and runnable model families across modalities."""

    def test_registry_catalog(self) -> None:
        summary = summarize_catalog()
        modalities = {row["modality"] for row in summary}
        self.assertEqual(
            modalities,
            {"tabular", "nlp_multimodal", "vision", "graphs", "time_series", "ensembles"},
        )
        available_names = {row["name"] for row in summary if row["available_now"]}
        self.assertIn("XGBoost", available_names)
        self.assertIn("LightGBM", available_names)
        self.assertIn("KerasTextTransformer", available_names)

    def test_tabular_classification_pipeline_stacking_tuning_shap(self) -> None:
        X_np, y_np = make_classification(
            n_samples=180, n_features=10, n_informative=6, random_state=42
        )
        df = pd.DataFrame(X_np, columns=[f"num_{i}" for i in range(10)])
        df["cat_col"] = np.where(df["num_0"] > 0, "A", "B")
        df.loc[0:5, "num_1"] = np.nan

        audit = audit_dataframe(df)
        self.assertEqual(audit.missing_counts["num_1"], 6)

        X_train, X_test, y_train, y_test = stratified_or_group_split(df, y_np, test_size=0.25)

        def make_pipe(est: object) -> Pipeline:
            prep = build_tabular_preprocessor(
                numeric_cols=audit.numeric_cols,
                categorical_cols=audit.categorical_cols,
            )
            return Pipeline([("prep", prep), ("model", est)])

        candidates = {
            **{k: make_pipe(v) for k, v in build_tabular_baselines("classification").items()},
            **{
                k: make_pipe(v)
                for k, v in build_tabular_gbdt_suite("classification", n_estimators=30).items()
            },
            "residual_mlp": make_pipe(
                TabularResidualMLPClassifier(hidden_dim=16, n_blocks=1, epochs=4, batch_size=32)
            ),
        }
        candidates["stacker"] = build_oof_stacker(
            [("xgb", candidates["xgboost"]), ("lgbm", candidates["lightgbm"])],
            task="classification",
            n_splits=3,
        )

        summary, oof = evaluate_classification_cv(candidates, X_train, y_train, n_splits=3, n_bootstrap=30)
        self.assertEqual(len(summary), len(candidates))
        self.assertGreater(summary.loc[0, "roc_auc"], 0.7)

        blended = blend_predictions({"xgb": oof["xgboost"], "lgbm": oof["lightgbm"]})
        self.assertEqual(blended.shape, oof["xgboost"].shape)

        opt_t, opt_f1 = find_optimal_threshold(y_train, oof["stacker"][:, 1])
        self.assertTrue(0.05 <= opt_t <= 0.95)
        self.assertGreater(opt_f1, 0.5)

        # Verify Optuna tuning and calibration
        def builder(trial: object) -> Pipeline:
            from lightgbm import LGBMClassifier

            return make_pipe(
                LGBMClassifier(
                    n_estimators=trial.suggest_int("n_estimators", 20, 40),
                    num_leaves=trial.suggest_int("num_leaves", 7, 15),
                    verbose=-1,
                    random_state=42,
                    n_jobs=1,
                )
            )

        best_params, best_auc, _ = tune_sklearn_cv(builder, X_train, y_train, n_trials=3, n_splits=3)
        self.assertIn("n_estimators", best_params)
        self.assertGreater(best_auc, 0.65)

        cal = calibrate_classifier(candidates["lightgbm"], method="sigmoid", cv=3)
        cal.fit(X_train, y_train)
        cal_probs = cal.predict_proba(X_test)[:, 1]
        self.assertEqual(len(cal_probs), len(X_test))

        # Verify permutation importance & SHAP
        fitted_lgbm = candidates["lightgbm"].fit(X_train, y_train)
        perm_df = compute_permutation_importance(fitted_lgbm, X_test, y_test, n_repeats=2)
        self.assertEqual(len(perm_df), X_test.shape[1])

        shap_df = compute_shap_summary(fitted_lgbm, X_test, max_samples=30)
        self.assertGreater(len(shap_df), 0)

        slice_df = slice_error_report(
            y_test, fitted_lgbm.predict(X_test), X_test["cat_col"], accuracy_score
        )
        self.assertEqual(len(slice_df), 2)

    def test_tabular_regression(self) -> None:
        X_np, y_np = make_regression(n_samples=120, n_features=6, noise=0.5, random_state=42)
        X_df = pd.DataFrame(X_np, columns=[f"f_{i}" for i in range(6)])
        prep = build_tabular_preprocessor(numeric_cols=list(X_df.columns))

        models = {
            **{
                k: Pipeline([("prep", prep), ("model", v)])
                for k, v in build_tabular_gbdt_suite("regression", n_estimators=30).items()
            },
            "residual_mlp_reg": Pipeline([
                ("prep", prep),
                ("model", TabularResidualMLPRegressor(hidden_dim=16, n_blocks=1, epochs=4)),
            ]),
        }
        summary, _ = evaluate_regression_cv(models, X_df, y_np, n_splits=3, n_bootstrap=20)
        self.assertEqual(len(summary), len(models))

    def test_nlp_text_models(self) -> None:
        texts = [
            "fraud alert unauthorized wire transfer",
            "suspicious login unknown device",
            "monthly grocery receipt payment",
            "coffee shop purchase approved",
            "phishing attempt blocked immediately",
            "payroll direct deposit confirmed",
            "stolen card chargeback investigation",
            "utility bill autopay completed",
        ]
        labels = np.array([1, 1, 0, 0, 1, 0, 1, 0])
        suite = build_tfidf_text_suite(max_features=50)
        for pipe in suite.values():
            pipe.fit(texts, labels)
            preds = pipe.predict(texts)
            self.assertEqual(len(preds), len(texts))

        transformer = build_keras_text_transformer(vocab_size=64, seq_len=12, num_classes=2, embed_dim=16, num_heads=2, ff_dim=32, num_layers=1)
        tokens = np.random.default_rng(42).integers(0, 64, size=(8, 12))
        out = transformer.predict(tokens, verbose=0)
        self.assertEqual(out.shape, (8, 1))

    def test_vision_and_graph_models(self) -> None:
        cnn = build_keras_vision_model(
            backbone="lightweight_cnn", input_shape=(32, 32, 3), num_classes=3, weights=None
        )
        imgs = np.random.default_rng(42).uniform(0, 255, size=(4, 32, 32, 3)).astype(np.float32)
        vis_out = cnn.predict(imgs, verbose=0)
        self.assertEqual(vis_out.shape, (4, 3))

        adj = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=np.float32)
        norm_adj = normalize_adjacency(adj)
        gnn = build_keras_graph_classifier(num_nodes=4, node_feat_dim=5, num_classes=2, hidden_dim=16)
        node_x = np.random.default_rng(42).normal(size=(2, 4, 5)).astype(np.float32)
        adj_batch = np.stack([norm_adj, norm_adj], axis=0)
        gnn_out = gnn.predict([node_x, adj_batch], verbose=0)
        self.assertEqual(gnn_out.shape, (2, 4, 1))

    def test_time_series_causality_and_models(self) -> None:
        dates = pd.date_range("2025-01-01", periods=60, freq="D")
        values = np.linspace(10.0, 40.0, 60) + np.sin(np.arange(60))
        df = pd.DataFrame({"date": dates, "y": values})

        feat_a = create_causal_time_features(df, time_col="date", target_col="y")
        df_perturbed = df.copy()
        df_perturbed.loc[50:, "y"] = 9999.0
        feat_b = create_causal_time_features(df_perturbed, time_col="date", target_col="y")
        # Modifying t >= 50 must never affect causal features for t < 50
        feature_cols = [c for c in feat_a.columns if c not in {"date", "y"}]
        pd.testing.assert_frame_equal(feat_a.loc[:49, feature_cols], feat_b.loc[:49, feature_cols])

        clean = feat_a.dropna().reset_index(drop=True)
        tr, va, te = chronological_split(clean, time_col="date", val_fraction=0.2, test_fraction=0.2)
        self.assertLess(tr["date"].max(), va["date"].min())
        self.assertLess(va["date"].max(), te["date"].min())

        for forecaster in build_lagged_gbdt_forecasters().values():
            forecaster.fit(tr[feature_cols], tr["y"])
            preds = forecaster.predict(te[feature_cols])
            self.assertEqual(len(preds), len(te))

        prophet = ProphetForecaster(yearly_seasonality=False, weekly_seasonality=True)
        prophet.fit(tr["date"], tr["y"])
        p_preds = prophet.predict(te["date"])
        self.assertEqual(len(p_preds), len(te))

        patch_model = build_keras_patch_attention_forecaster(lookback=16, patch_len=4, horizon=1, embed_dim=16, num_heads=2)
        seqs = np.random.default_rng(42).normal(size=(4, 16, 1)).astype(np.float32)
        patch_out = patch_model.predict(seqs, verbose=0)
        self.assertEqual(patch_out.shape, (4, 1))


if __name__ == "__main__":
    unittest.main()
