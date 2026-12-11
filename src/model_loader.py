"""Backward-compatible imports for model inference."""

from src.modeling.inference import (
    CLASS_NAMES,
    LOAD_ERROR,
    MODELS_LOADED,
    cnn_model,
    extract_features,
    kmeans_mapping,
    kmeans_model,
    knn_model,
    predict_single,
)

__all__ = [
    "CLASS_NAMES",
    "LOAD_ERROR",
    "MODELS_LOADED",
    "cnn_model",
    "extract_features",
    "kmeans_mapping",
    "kmeans_model",
    "knn_model",
    "predict_single",
]
