#src/config.py
import os
import torch

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define paths relative to the script location
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_ROOT = os.path.join(PROJECT_ROOT, "Dataset")
UPLOAD_DIR = os.path.join(PROJECT_ROOT, "static", "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Ensure models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)

# Hyperparameters
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
KNN_NEIGHBORS = 5
RANDOM_SEED = 42
NUM_CLASSES = 2

# Model Paths
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "cnn_model.pth")
KNN_SAVE_PATH   = os.path.join(MODELS_DIR, "knn_model.joblib")
KMEANS_SAVE_PATH = os.path.join(MODELS_DIR, "kmeans_model.joblib")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
