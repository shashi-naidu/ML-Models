"""Structured ML models organized by modality."""

from models.registry import MODEL_CATALOG, ModelCatalogEntry, summarize_catalog

__all__ = ["MODEL_CATALOG", "ModelCatalogEntry", "summarize_catalog"]
