"""Load model artifacts and expose application inference helpers."""

import torch
import joblib
import numpy as np
import os
from src.modeling.architectures.cnn import CNN
from src.config import DEVICE, NUM_CLASSES, MODEL_SAVE_PATH, KNN_SAVE_PATH, KMEANS_SAVE_PATH
import cv2 # ADDED IMPORT for robust grayscale conversion

# Try to read num_classes file produced at training time
NUM_CLASSES_FILE = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "num_classes.txt")

# Global model variables
cnn_model = None
knn_model = None
kmeans_model = None
kmeans_mapping = None
MODELS_LOADED = False
LOAD_ERROR = None
CLASS_NAMES = ["Healthy", "Tumor"]

print("--- Loading Models ---")

try:
    # determine number of classes
    if os.path.exists(NUM_CLASSES_FILE):
        with open(NUM_CLASSES_FILE, "r") as f:
            num_classes = int(f.read().strip())
        print(f"num_classes read from file: {num_classes}")
    else:
        num_classes = NUM_CLASSES
        print(f"num_classes file not found — falling back to config.NUM_CLASSES: {num_classes}")

    classes_file = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "classes.txt")
    if os.path.exists(classes_file):
        with open(classes_file, "r") as f:
            CLASS_NAMES = [line.strip() for line in f if line.strip()]

    # 1. Load CNN
    if os.path.exists(MODEL_SAVE_PATH):
        cnn_model = CNN(num_classes)
        state = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
        try:
            cnn_model.load_state_dict(state)
            cnn_model.to(DEVICE)
            cnn_model.eval()
            print("✅ CNN Loaded")
        except RuntimeError as e:
            # Incompatible shapes (usually num_classes mismatch) — surface the problem clearly
            raise RuntimeError(f"CNN state dict incompatible: {e}.\nEnsure the saved model matches the expected num_classes ({num_classes}).")
    else:
        print(f"⚠️ CNN file missing: {MODEL_SAVE_PATH}")

    # 2. Load KNN
    if os.path.exists(KNN_SAVE_PATH):
        knn_model = joblib.load(KNN_SAVE_PATH)
        print("✅ KNN Loaded")
    else:
        print(f"⚠️ KNN file missing: {KNN_SAVE_PATH}")

    # 3. Load KMeans + Mapping
    if os.path.exists(KMEANS_SAVE_PATH):
        kmeans_model, kmeans_mapping = joblib.load(KMEANS_SAVE_PATH)
        print("✅ KMeans Loaded")
    else:
        print(f"⚠️ KMeans file missing: {KMEANS_SAVE_PATH}")

    MODELS_LOADED = cnn_model is not None
    if not MODELS_LOADED:
        LOAD_ERROR = f"CNN model file is missing: {MODEL_SAVE_PATH}"

except Exception as e:
    LOAD_ERROR = str(e)
    print(f"❌ Error loading models: {e}")


def _to_tensor_from_np(img_array):
    """
    Convert numpy arrays in either (H, W), (H, W, 1) or (1, H, W) to a float tensor
    shaped (1, 1, H, W) ready for the CNN.
    """
    arr = img_array
    if isinstance(arr, np.ndarray):
        if arr.ndim == 2:  # H, W
            arr = arr[np.newaxis, :, :]
        elif arr.ndim == 3 and arr.shape[2] == 1:  # H, W, 1
            arr = np.transpose(arr, (2, 0, 1))
        elif arr.ndim == 3 and arr.shape[0] == 1:  # 1, H, W already
            pass
        else:
            # Try to handle (H, W, 3) by converting to grayscale
            # FIXED: Use cv2 for explicit grayscale conversion
            if arr.ndim == 3 and arr.shape[2] == 3: # Assuming H, W, 3 for color
                # Convert to uint8 first, as cvtColor expects it
                arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            arr = arr[np.newaxis, :, :]
    else:
        raise ValueError("Input must be a numpy array")

    tensor = torch.from_numpy(arr).float().unsqueeze(0)  # (1, 1, H, W)
    return tensor


def extract_features(img_array):
    """
    Convert preprocessed image to CNN features
    img_array: numpy array of shape (H, W), (H, W, 1) or (1, H, W)
    returns: numpy array shape (1, n_features)
    """
    if cnn_model is None:
        raise ValueError("CNN model is not loaded.")

    img_tensor = _to_tensor_from_np(img_array)

    with torch.no_grad():
        _, features = cnn_model(img_tensor.to(DEVICE))

    feats = features.cpu().numpy()
    # ensure shape (1, n_features)
    return feats.reshape(feats.shape[0], -1)


def predict_single(preprocessed_img, pipeline="cnn"):
    if not MODELS_LOADED:
        raise RuntimeError(f"Models failed to load properly.\nError: {LOAD_ERROR}")

    pipeline = pipeline.lower()

    # CNN Path
    if pipeline == "cnn":
        if cnn_model is None:
            raise ValueError("CNN model file is missing.")

        img_tensor = _to_tensor_from_np(preprocessed_img)
        with torch.no_grad():
            outputs, _ = cnn_model(img_tensor.to(DEVICE))
            probs = torch.softmax(outputs, dim=1)
            pred = outputs.argmax(dim=1).item()
            prob = probs[0][pred].item()
        return int(pred), float(prob)

    # CNN -> KNN
    elif pipeline == "cnn_knn":
        if knn_model is None:
            raise ValueError("KNN model file is missing.")
        features = extract_features(preprocessed_img)
        pred = knn_model.predict(features)[0]
        probs = knn_model.predict_proba(features)[0] if hasattr(knn_model, "predict_proba") else None
        conf = float(probs[int(pred)]) if probs is not None else 0.0
        return int(pred), conf

    # CNN -> KMEANS
    elif pipeline == "cnn_kmeans":
        if kmeans_model is None or kmeans_mapping is None:
            raise ValueError("KMeans model or mapping is missing.")
        features = extract_features(preprocessed_img)
        cluster = kmeans_model.predict(features)[0]
        pred = kmeans_mapping.get(int(cluster), 0)

        # Confidence: inverse normalized distance to centroid
        d = np.linalg.norm(features - kmeans_model.cluster_centers_[cluster], axis=1)
        dist = float(d.min())
        # rough normalization: max distance across centers
        center_dists = np.linalg.norm(kmeans_model.cluster_centers_ - features, axis=1)
        max_dist = float(center_dists.max()) if center_dists.size > 0 else 1.0
        conf = max(0.0, min(1.0, 1.0 - (dist / max_dist))) if max_dist > 0 else 0.5
        return int(pred), float(conf)

    else:
        raise ValueError(f"Pipeline '{pipeline}' is not supported or invalid.")
