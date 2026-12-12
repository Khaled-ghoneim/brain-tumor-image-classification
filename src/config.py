"""Shared paths, task definitions, and image settings."""

from pathlib import Path
import os

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Dataset"
MODEL_DIR = PROJECT_ROOT / "models"
UPLOAD_DIR = PROJECT_ROOT / "static" / "uploads"
TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
IMAGE_SIZE = 128
RANDOM_SEED = 42
DEVICE_REQUEST = os.environ.get("BRAINSCAN_DEVICE", "auto").lower()
if DEVICE_REQUEST not in {"auto", "cpu", "cuda"}:
    raise ValueError("BRAINSCAN_DEVICE must be auto, cpu, or cuda")
if DEVICE_REQUEST == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("BRAINSCAN_DEVICE=cuda, but PyTorch cannot access a CUDA GPU")
DEVICE = torch.device(
    "cuda" if DEVICE_REQUEST == "cuda" or
    (DEVICE_REQUEST == "auto" and torch.cuda.is_available()) else "cpu"
)

TASKS = {
    "modality": ("CT", "MRI"),
    "ct_tumor": ("Healthy", "Tumor"),
    "mri_tumor": ("Healthy", "Tumor"),
    "mri_subtype": ("glioma", "meningioma", "pituitary"),
}
MODALITY_FOLDERS = {
    "CT": "Brain Tumor CT scan Images",
    "MRI": "Brain Tumor MRI images",
}
