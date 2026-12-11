"""Backward-compatible imports for the CNN architecture and legacy training."""

from src.modeling.architectures.cnn import CNN
from src.modeling.training.legacy import get_features_and_labels, train_cnn

__all__ = ["CNN", "get_features_and_labels", "train_cnn"]
