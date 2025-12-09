# src/model_code/knn.py
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def train_knn(train_features, train_labels, test_features, test_labels, k):
    """
    Train KNN, return both model and accuracy
    """
    # NOTE: train.py handles joblib.dump, removed redundant saving here.
    
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(train_features, train_labels)

    preds = knn.predict(test_features)
    acc = accuracy_score(test_labels, preds)

    print("KNN Accuracy:", acc)

    return knn, acc