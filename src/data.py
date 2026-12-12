"""Discover task labels and create duplicate-aware train/validation/test sets."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from src.config import DATA_DIR, IMAGE_SIZE, MODALITY_FOLDERS, RANDOM_SEED, TASKS

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


class ScanDataset(Dataset):
    """A small ImageFolder-like dataset whose labels are explicit in each task."""

    def __init__(self, samples, transform=IMAGE_TRANSFORM):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_samples(task):
    """Return (path, class_id) records for modality, tumor, or subtype tasks."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; choose from {', '.join(TASKS)}")

    samples = []
    if task == "modality":
        for label, (modality, folder_name) in enumerate(MODALITY_FOLDERS.items()):
            folder = DATA_DIR / folder_name
            samples.extend((path, label) for path in _images(folder))
    else:
        modality = "CT" if task == "ct_tumor" else "MRI"
        root = DATA_DIR / MODALITY_FOLDERS[modality]
        if task in ("ct_tumor", "mri_tumor"):
            for label, name in enumerate(TASKS[task]):
                samples.extend((path, label) for path in _images(root / name))
        else:
            # These classes are inferred from MRI filenames, not verified labels.
            tumor_folder = root / "Tumor"
            for label, subtype in enumerate(TASKS[task]):
                samples.extend(
                    (path, label) for path in _images(tumor_folder)
                    if path.stem.lower().startswith(subtype)
                )

    if not samples:
        raise FileNotFoundError(f"No images found for task {task!r} under {DATA_DIR}")
    counts = np.bincount([label for _, label in samples], minlength=len(TASKS[task]))
    if np.any(counts < 5):
        raise ValueError(f"Task {task!r} needs at least five images per class; counts={counts.tolist()}")
    return samples


def _images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in folder.rglob("*") if path.suffix.lower() in extensions)


def _split_indices(samples):
    labels = np.asarray([label for _, label in samples])
    groups = np.asarray([_hash_file(path) for path, _ in samples])
    indices = np.arange(len(samples))
    first = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_val, test = next(first.split(indices, labels, groups))
    second = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED + 1)
    train_rel, val_rel = next(second.split(train_val, labels[train_val], groups[train_val]))
    return train_val[train_rel], train_val[val_rel], test


def make_loaders(task, batch_size):
    """Create fixed, exact-copy-grouped splits for fair model comparisons."""
    samples = discover_samples(task)
    train, validation, test = _split_indices(samples)
    dataset = ScanDataset(samples)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    loaders = [
        DataLoader(Subset(dataset, ids.tolist()), batch_size=batch_size,
                   shuffle=shuffle, generator=generator if shuffle else None)
        for ids, shuffle in ((train, True), (validation, False), (test, False))
    ]
    return (*loaders, list(TASKS[task]))
