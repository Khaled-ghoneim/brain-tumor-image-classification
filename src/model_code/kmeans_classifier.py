# src/model_code/kmeans_classifier.py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score

def train_kmeans(train_features, train_labels, test_features, test_labels, n_clusters):
    """
    Train K-Means, return model, mapping, and accuracy
    """
    # NOTE: train.py handles joblib.dump, removed redundant saving here.
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(train_features)

    # Map clusters to labels using TRAIN data (no test leak)
    train_preds = kmeans.predict(train_features)
    mapping = {}
    for cluster in range(n_clusters):
        indices = np.where(train_preds == cluster)[0]
        if len(indices) == 0:
            mapping[cluster] = 0  # Default to 0 if empty
            continue
        most_common = np.bincount(train_labels[indices]).argmax()
        mapping[cluster] = most_common

    # Evaluate on test with mapping
    test_preds = kmeans.predict(test_features)
    test_preds_mapped = np.array([mapping.get(c, 0) for c in test_preds])  # Default 0 if missing
    acc = accuracy_score(test_labels, test_preds_mapped)
    print("K-Means Accuracy:", acc)

    # CRITICAL FIX: Ensure all three values expected by train.py are returned
    return kmeans, mapping, acc