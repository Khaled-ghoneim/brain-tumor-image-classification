"""Research-only inference with a pretrained single-slice FLAIR segmenter."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import DEVICE


MODEL_ID = "kiselyovd/brain-mri-segmentation"
# Pin the model repository revision so later upstream updates do not silently
# change inference behavior. This is the short commit ID shown on the model card.
MODEL_REVISION = "24899eb"


@lru_cache(maxsize=1)
def _load_model():
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForSemanticSegmentation.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    model.to(DEVICE)
    model.eval()
    return processor, model


def segment_flair_slice(image: Image.Image) -> np.ndarray:
    """Return a binary mask aligned to one RGB FLAIR MRI slice.

    The model card only supports a single FLAIR slice. This function deliberately
    does not perform modality recognition or claim that an arbitrary MRI is FLAIR.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("Segmentation input must be a PIL image.")
    if image.width < 2 or image.height < 2:
        raise ValueError("The image is too small to segment.")

    image = image.convert("RGB")
    processor, model = _load_model()
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits
        logits = F.interpolate(
            logits,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )
        mask = logits.argmax(dim=1)[0]

    return mask.to("cpu").numpy().astype(np.uint8)
