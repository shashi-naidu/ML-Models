# Prestigious Portfolio Project Blueprints

Use the shared building blocks in `core/` and `models/` to assemble high-rigor, end-to-end ML systems instead of toy scripts.

## 1. FinTech Transaction Fraud & Risk Engine
- **Modules:** `models/tabular/gbdt_models.py`, `models/graphs/gnn_models.py`, `models/ensembles/stacking.py`, `core/evaluation.py`
- **Architecture:** Engineer entity-level velocity features + graph embeddings from transaction adjacency, combine `XGBoost` + `LightGBM` + `TabularResidualMLP` via out-of-fold stacking, calibrate probabilities, and optimize decision thresholds on expected financial loss (`FP_cost` vs `FN_cost`) rather than accuracy.

## 2. Clinical Triage & Multimodal Diagnostics
- **Modules:** `models/vision/vision_models.py`, `models/tabular/gbdt_models.py`, `core/explainability.py`
- **Architecture:** Extract image representations (`EfficientNetB0` / `ConvNeXtTiny` / `DINOv2`), fuse with patient EHR tabular features, use `GroupKFold` by patient ID to prevent leakage, report PR-AUC with 95% bootstrap confidence intervals, and surface SHAP feature attributions.

## 3. Industrial Predictive Maintenance & Energy Forecasting
- **Modules:** `models/time_series/forecasting_models.py`, `core/preprocessing.py`, `core/tuning.py`
- **Architecture:** Build strictly causal lag/rolling telemetry features, enforce `chronological_split`, compare `LaggedGBDTForecaster`, `ProphetForecaster`, and `KerasPatchAttention`, and quantify slice errors across peak vs off-peak regimes.

## 4. High-Precision Domain Document Classifier & Reranker
- **Modules:** `models/nlp_multimodal/text_models.py`, `core/evaluation.py`
- **Architecture:** Establish calibrated sublinear TF-IDF + `LightGBM` baselines first, then upgrade to `KerasTextTransformer` or fine-tuned `DeBERTa-v3` cross-encoders evaluated on precision@k and F1.
