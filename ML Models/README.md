# ML Models Workspace

A structured, modular machine learning workbench designed to compare, benchmark, tune, calibrate, and ensemble top-performing models across data modalities without train/test leakage.

## Directory Structure

```text
ML Models/
├── README.md
├── requirements.txt             # Verified core packages in current environment
├── requirements-optional.txt    # Optional PyTorch / HF / CatBoost / CV / GNN extensions
├── core/                        # Leak-free preprocessing, CV evaluation, Optuna tuning, SHAP
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── tuning.py
│   └── explainability.py
├── models/                      # Model builders organized by modality
│   ├── __init__.py
│   ├── registry.py              # Unified lookup table across modalities
│   ├── tabular/
│   │   ├── __init__.py
│   │   ├── gbdt_models.py       # XGBoost, LightGBM, HistGBM, optional CatBoost
│   │   └── deep_tabular.py      # Keras Residual MLP + optional TabPFN / FT-Transformer
│   ├── nlp_multimodal/
│   │   ├── __init__.py
│   │   └── text_models.py       # TF-IDF + GBDT/Linear, Keras Transformer Encoder, optional DeBERTa
│   ├── vision/
│   │   ├── __init__.py
│   │   └── vision_models.py     # Keras ConvNeXt / EfficientNet / Custom CNN, optional DINOv2/YOLO/SAM2
│   ├── graphs/
│   │   ├── __init__.py
│   │   └── gnn_models.py        # Keras Message-Passing GraphSAGE/GAT layers, optional PyG adapter
│   ├── time_series/
│   │   ├── __init__.py
│   │   └── forecasting_models.py # Lagged GBDT, Prophet, Keras Patch-Attention, optional Chronos/TimesFM
│   └── ensembles/
│       ├── __init__.py
│       └── stacking.py          # Out-of-fold Stacking, Blending, Calibration & Threshold Tuning
├── pipelines/                   # Runnable end-to-end training & accuracy-maximization scripts
│   ├── __init__.py
│   ├── benchmark_tabular.py
│   └── benchmark_timeseries.py
├── projects/                    # Blueprints for flagship portfolio systems
│   └── README.md
└── tests/
    └── test_suite.py
```

## Quick Start

Run the verification suite:

```powershell
python -m unittest tests/test_suite.py -v
```

Run the tabular benchmark + Optuna tuning + calibration + stacking pipeline:

```powershell
python -m pipelines.benchmark_tabular
```

Run the chronological time-series forecasting benchmark:

```powershell
python -m pipelines.benchmark_timeseries
```

## Accuracy-Maximization Principles Built In

1. **Strict Featurization Ordering:** Train/validation/test splits happen *before* any scaler, imputer, encoder, or feature selector is fitted.
2. **Missingness Awareness:** Missing values are profiled first and preserved with indicator flags (`add_indicator=True`) alongside domain-appropriate imputation.
3. **Metric-Aligned Optimization:** Reports ROC-AUC, PR-AUC, F1, balanced accuracy, RMSE, and MAE with 95% bootstrap confidence intervals, probability calibration, and optimal decision-threshold search.
4. **Ensembling:** Diverse model families are combined via out-of-fold stacking (`models/ensembles/stacking.py`) so uncorrelated errors cancel out.
