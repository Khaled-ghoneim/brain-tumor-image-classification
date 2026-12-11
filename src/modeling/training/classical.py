"""Training helpers for the legacy feature-based KNN and K-Means models."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier


def train_knn(train_features, train_labels, test_features, test_labels, k: int):
    """Fit KNN on training features and return its held-out accuracy."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)
    accuracy = accuracy_score(test_labels, predictions)
    print("KNN Accuracy:", accuracy)
    return model, accuracy


def train_kmeans(
    train_features,
    train_labels,
    test_features,
    test_labels,
    n_clusters: int,
):
    """Fit K-Means, map clusters using training labels, and report test accuracy."""
    model = KMeans(n_clusters=n_clusters, random_state=42)
    model.fit(train_features)

    train_clusters = model.predict(train_features)
    mapping = {}
    for cluster in range(n_clusters):
        cluster_labels = train_labels[train_clusters == cluster]
        mapping[cluster] = int(np.bincount(cluster_labels).argmax()) if len(cluster_labels) else 0

    test_clusters = model.predict(test_features)
    predictions = np.asarray([mapping.get(cluster, 0) for cluster in test_clusters])
    accuracy = accuracy_score(test_labels, predictions)
    print("K-Means Accuracy:", accuracy)
    return model, mapping, accuracy
