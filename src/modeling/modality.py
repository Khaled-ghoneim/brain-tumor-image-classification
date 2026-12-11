"""Inference helpers for the CT-versus-MRI modality recognizer."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch

from src.config import DEVICE, MODELS_DIR
from src.helpers import preprocess_image
from src.modality_data import MODALITY_NAMES
from src.modeling.architectures.modality import ModalityCNN


MODEL_DIR = Path(MODELS_DIR) / "modality"
MODEL_PATH = MODEL_DIR / "modality_model.pth"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
CONFIDENCE_THRESHOLD = 0.70


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"CT/MRI modality model is missing: {MODEL_PATH}. "
            "Train it with `python -m src.modality_train`."
        )
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Modality model metadata is missing: {METADATA_PATH}")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("class_names") != MODALITY_NAMES:
        raise ValueError("Modality model class order does not match the application.")

    model = ModalityCNN(num_classes=len(MODALITY_NAMES))
    state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


def predict_modality(image_path: str | Path) -> tuple[str, float]:
    """Predict CT, MRI, or Uncertain for one local image path."""
    model = _load_model()
    image = preprocess_image(str(image_path))
    tensor = torch.from_numpy(image).float().unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logits, _ = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        score, class_index = probabilities.max(dim=0)

    confidence = float(score.cpu())
    if confidence < CONFIDENCE_THRESHOLD:
        return "Uncertain", confidence
    return MODALITY_NAMES[int(class_index)], confidence
