"""Model architectures available to every pipeline stage."""

from torch import nn
from torchvision import models


class SmallCNN(nn.Module):
    """Compact baseline CNN for quick, readable experiments."""

    def __init__(self, number_of_classes, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, number_of_classes))

    def forward(self, images):
        return self.classifier(self.features(images).flatten(start_dim=1))


def build_model(name, number_of_classes, dropout=0.2):
    """Build a model with one grayscale input channel and task-specific outputs."""
    if name == "small_cnn":
        return SmallCNN(number_of_classes, dropout)
    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, number_of_classes))
        return model
    raise ValueError(f"Unknown model {name!r}; choose small_cnn or resnet18")
