"""Backward-compatible import for legacy K-Means training."""

from src.modeling.training.classical import train_kmeans

__all__ = ["train_kmeans"]
