# src/dataset.py
import hashlib
import os
import numpy as np
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, ConcatDataset, Subset
from sklearn.model_selection import StratifiedGroupKFold
from src.config import DATA_ROOT, IMAGE_SIZE, BATCH_SIZE, RANDOM_SEED
import cv2

# Histogram equalization transform
class HistEqualize:
    def __call__(self, img):
        # Normalize RGB, RGBA, and already-grayscale inputs before OpenCV.
        # COLOR_RGB2GRAY rejects four-channel RGBA images in the local data.
        img_np = np.asarray(img.convert("L"), dtype=np.uint8)
        eq_img = cv2.equalizeHist(img_np)
        return Image.fromarray(eq_img)

# Compose transforms
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    HistEqualize(),
    transforms.ToTensor()
])


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def get_dataloaders():
    ct_path = os.path.join(DATA_ROOT, "Brain Tumor CT scan Images")
    mri_path = os.path.join(DATA_ROOT, "Brain Tumor MRI images")

    if not os.path.isdir(ct_path) or not os.path.isdir(mri_path):
        raise FileNotFoundError(
            f"Expected CT and MRI folders under {DATA_ROOT!r}; "
            "see the README for the required directory layout."
        )

    ct = datasets.ImageFolder(ct_path, transform=transform)
    mri = datasets.ImageFolder(mri_path, transform=transform)
    if not ct.samples or not mri.samples:
        raise ValueError("Both CT and MRI datasets must contain labeled images.")

    if ct.class_to_idx != mri.class_to_idx:
        raise ValueError("CT & MRI classes mismatch!")

    dataset = ConcatDataset([ct, mri])
    samples = ct.samples + mri.samples
    targets = [label for _, label in samples]
    # Stratify by the joint modality/class category while grouping exact file
    # duplicates. This prevents byte-identical images from crossing folds.
    strata = [
        f"{'CT' if index < len(ct.samples) else 'MRI'}/{ct.classes[label]}"
        for index, label in enumerate(targets)
    ]
    groups = [_file_sha256(path) for path, _ in samples]
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    train_idx, test_idx = next(
        splitter.split(np.zeros(len(targets)), strata, groups=groups)
    )

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader, ct.classes
