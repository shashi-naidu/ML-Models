"""Unified model catalog across all data modalities."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCatalogEntry:
    """Metadata describing a model family, its module path, and dependency status."""

    name: str
    modality: str
    module_path: str
    required_package: str
    description: str

    @property
    def is_available(self) -> bool:
        return importlib.util.find_spec(self.required_package) is not None


MODEL_CATALOG: tuple[ModelCatalogEntry, ...] = (
    ModelCatalogEntry("XGBoost", "tabular", "models.tabular.gbdt_models", "xgboost", "Regularized second-order gradient boosted trees"),
    ModelCatalogEntry("LightGBM", "tabular", "models.tabular.gbdt_models", "lightgbm", "Leaf-wise histogram gradient boosted trees"),
    ModelCatalogEntry("HistGradientBoosting", "tabular", "models.tabular.gbdt_models", "sklearn", "Scikit-learn native histogram GBDT"),
    ModelCatalogEntry("CatBoost", "tabular", "models.tabular.gbdt_models", "catboost", "Symmetric trees with ordered target statistics (optional)"),
    ModelCatalogEntry("TabularResidualMLP", "tabular", "models.tabular.deep_tabular", "keras", "Keras LayerNorm+SiLU residual neural network"),
    ModelCatalogEntry("TabPFN", "tabular", "models.tabular.deep_tabular", "tabpfn", "In-context tabular foundation transformer (optional)"),
    ModelCatalogEntry("TFIDF_Suite", "nlp_multimodal", "models.nlp_multimodal.text_models", "sklearn", "Sublinear TF-IDF + calibrated Logistic/LightGBM"),
    ModelCatalogEntry("KerasTextTransformer", "nlp_multimodal", "models.nlp_multimodal.text_models", "keras", "Multi-head self-attention sequence encoder"),
    ModelCatalogEntry("DeBERTa_v3", "nlp_multimodal", "models.nlp_multimodal.text_models", "transformers", "Pretrained encoder transformer via HuggingFace (optional)"),
    ModelCatalogEntry("KerasConvNeXt_EfficientNet", "vision", "models.vision.vision_models", "keras", "Modern ConvNet backbones & lightweight separable CNN"),
    ModelCatalogEntry("DINOv2_YOLO", "vision", "models.vision.vision_models", "timm", "Self-supervised ViT / object detection adapters (optional)"),
    ModelCatalogEntry("KerasGraphMessagePassing", "graphs", "models.graphs.gnn_models", "keras", "GraphSAGE-style residual message-passing GNN"),
    ModelCatalogEntry("PyG_GATv2", "graphs", "models.graphs.gnn_models", "torch_geometric", "PyTorch Geometric multi-head graph attention (optional)"),
    ModelCatalogEntry("LaggedGBDTForecaster", "time_series", "models.time_series.forecasting_models", "lightgbm", "Causal lag/rolling-feature LightGBM & XGBoost"),
    ModelCatalogEntry("ProphetForecaster", "time_series", "models.time_series.forecasting_models", "prophet", "Decomposable trend + Fourier seasonality forecaster"),
    ModelCatalogEntry("KerasPatchAttention", "time_series", "models.time_series.forecasting_models", "keras", "PatchTST-inspired sub-series attention forecaster"),
    ModelCatalogEntry("Chronos", "time_series", "models.time_series.forecasting_models", "chronos", "Zero-shot time-series foundation model (optional)"),
    ModelCatalogEntry("OOFStackingEnsemble", "ensembles", "models.ensembles.stacking", "sklearn", "Out-of-fold stacking, calibration, and threshold tuning"),
)


def summarize_catalog() -> list[dict[str, str | bool]]:
    """Return a structured summary table of all registered models and readiness."""
    return [
        {
            "name": entry.name,
            "modality": entry.modality,
            "available_now": entry.is_available,
            "module": entry.module_path,
            "description": entry.description,
        }
        for entry in MODEL_CATALOG
    ]
