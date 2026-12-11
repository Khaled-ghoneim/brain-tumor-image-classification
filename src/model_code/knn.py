"""Backward-compatible import for legacy KNN training."""

from src.modeling.training.classical import train_knn

__all__ = ["train_knn"]
