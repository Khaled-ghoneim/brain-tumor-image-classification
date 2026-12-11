#src/train.py
import torch
import numpy as np
import joblib
import os
from src.dataset import get_dataloaders
from src.modeling.training.legacy import train_cnn, get_features_and_labels
from src.modeling.training.classical import train_knn, train_kmeans

from src.config import (
    MODEL_SAVE_PATH, KNN_SAVE_PATH, KMEANS_SAVE_PATH, MODELS_DIR,
    DEVICE, KNN_NEIGHBORS
)

NUM_CLASSES_FILE = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "num_classes.txt")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    # 1. Prepare Data
    print("Loading Data...")
    train_loader, test_loader, classes = get_dataloaders()
    print(f"Classes detected: {classes}")

    # Update NUM_CLASSES dynamically based on dataset
    current_num_classes = len(classes)

    # 2. Train CNN
    print("Starting CNN Training...")
    cnn_model = train_cnn(train_loader, current_num_classes)

    # Save CNN weights
    torch.save(cnn_model.state_dict(), MODEL_SAVE_PATH)
    print(f"CNN Model saved to {MODEL_SAVE_PATH}")

    # Save num_classes so loader can reconstruct architecture
    with open(NUM_CLASSES_FILE, "w") as f:
        f.write(str(current_num_classes))
    with open(os.path.join(os.path.dirname(MODEL_SAVE_PATH), "classes.txt"), "w") as f:
        f.write("\n".join(classes))
    print(f"Wrote num_classes ({current_num_classes}) to {NUM_CLASSES_FILE}")

    # 3. Extract Features for Hybrid Models
    print("Extracting features for hybrid training...")
    train_feats, train_labels = get_features_and_labels(cnn_model, train_loader)
    test_feats, test_labels = get_features_and_labels(cnn_model, test_loader)

    # 4. Train KNN
    print(f"Training KNN (k={KNN_NEIGHBORS})...")
    knn_model, knn_acc = train_knn(train_feats, train_labels, test_feats, test_labels, k=KNN_NEIGHBORS)
    joblib.dump(knn_model, KNN_SAVE_PATH)
    print(f"KNN Model saved to {KNN_SAVE_PATH}")

    # 5. Train K-Means
    print(f"Training K-Means (clusters={current_num_classes})...")
    kmeans_model, mapping, kmeans_acc = train_kmeans(
        train_feats, train_labels, test_feats, test_labels, n_clusters=current_num_classes
    )
    joblib.dump((kmeans_model, mapping), KMEANS_SAVE_PATH)
    print(f"KMeans Model + mapping saved to {KMEANS_SAVE_PATH}")

    print("\n--- Final Results ---")
    print(f"KNN Accuracy: {knn_acc:.4f}")
    print(f"K-Means Accuracy: {kmeans_acc:.4f}")


if __name__ == "__main__":
    main()
