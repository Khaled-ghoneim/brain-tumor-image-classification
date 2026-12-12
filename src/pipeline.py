"""Run modality, matching tumor detection, and optional MRI subtype stages."""

from functools import lru_cache
import torch

from src.config import DEVICE, MODEL_DIR
from src.data import IMAGE_TRANSFORM
from src.model import build_model


@lru_cache(maxsize=None)
def _load_stage(task):
    path = MODEL_DIR / task / "model.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {task} model: {path}. Train and select a run first.")
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model = build_model(checkpoint["model_name"], len(checkpoint["class_names"]),
                        checkpoint.get("dropout", 0.2)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["class_names"]


def _predict(task, image):
    model, classes = _load_stage(task)
    tensor = IMAGE_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax())
    return {"label": classes[index], "score": float(probabilities[index])}


def predict_pipeline(image):
    """Return stage-by-stage results for one scan image."""
    modality = _predict("modality", image)
    task = "ct_tumor" if modality["label"] == "CT" else "mri_tumor"
    tumor = _predict(task, image)
    result = {"modality": modality, "tumor": tumor, "tumor_task": task}
    if modality["label"] == "MRI" and tumor["label"] == "Tumor":
        result["subtype"] = _predict("mri_subtype", image)
    return result
