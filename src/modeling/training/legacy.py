"""Training utilities for the original pooled CNN feature pipeline."""

import numpy as np
import torch
import torch.optim as optim
from torch import nn

from src.config import DEVICE, EPOCHS, LR
from src.modeling.architectures.cnn import CNN


def train_cnn(train_loader, num_classes: int):
    model = CNN(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs, _ = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch + 1}/{EPOCHS}] Loss: {total_loss / len(train_loader):.4f}")
    return model


def get_features_and_labels(model, loader):
    """Extract CNN feature vectors and labels for KNN and K-Means."""
    model.eval()
    features_list = []
    labels_list = []
    print("Extracting features from CNN...")
    with torch.no_grad():
        for images, labels in loader:
            _, features = model(images.to(DEVICE))
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.vstack(features_list), np.concatenate(labels_list)
