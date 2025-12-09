# src/model_code/cnn.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from config import EPOCHS, LR, DEVICE

class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.ReLU(), nn.MaxPool2d(2)
        )

        self.fc1 = nn.Linear(128 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        feats = torch.relu(self.fc1(x))
        out = self.fc2(feats)
        return out, feats

def train_cnn(train_loader, num_classes):
    model = CNN(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs, _ = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss/len(train_loader):.4f}")

    return model

def get_features_and_labels(model, loader):
    """
    Runs data through the CNN to get feature vectors (fc1 output)
    and corresponding labels for KNN/K-Means training.
    """
    model.eval()
    features_list = []
    labels_list = []

    print("Extracting features from CNN...")
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            
            # Get the second return value (feats) from your CNN class
            _, feats = model(images) 
            
            features_list.append(feats.cpu().numpy())
            labels_list.append(labels.numpy())

    # Concatenate all batches into one large array
    features = np.vstack(features_list)
    labels = np.concatenate(labels_list)
    
    return features, labels
