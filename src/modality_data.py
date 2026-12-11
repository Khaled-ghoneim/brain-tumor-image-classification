"""Exact-duplicate-grouped data for CT-versus-MRI modality recognition."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from src.baseline_data import _split_indices
from src.config import DATA_ROOT, PROJECT_ROOT, RANDOM_SEED
from src.data_audit import _sha256_file
from src.dataset import transform


MODALITY_NAMES = ["CT", "MRI"]
MODALITY_BATCH_SIZE = 32
PROJECT_ROOT_PATH = Path(PROJECT_ROOT)
DATA_ROOT_PATH = Path(DATA_ROOT)
MANIFEST_PATH = PROJECT_ROOT_PATH / "docs" / "data_manifest.csv"
MODALITY_ROOTS = {
    "CT": DATA_ROOT_PATH / "Brain Tumor CT scan Images",
    "MRI": DATA_ROOT_PATH / "Brain Tumor MRI images",
}


class ModalityDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        return transform(image), label


@dataclass
class ModalityData:
    dataset: ModalityDataset
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    split_rows: list[dict[str, str]]
    counts: dict[str, int]
    manifest_fingerprint: str


def load_modality_data() -> ModalityData:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Data manifest not found at {MANIFEST_PATH}. Run `python -m src.data_audit` first."
        )

    manifest_bytes = MANIFEST_PATH.read_bytes()
    fingerprint = hashlib.sha256(manifest_bytes).hexdigest()
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as stream:
        manifest = {row["relative_path"]: row for row in csv.DictReader(stream)}

    samples: list[tuple[Path, int]] = []
    group_ids: list[str] = []
    stable_ids: list[str] = []
    labels: list[int] = []
    for modality_index, modality in enumerate(MODALITY_NAMES):
        root = MODALITY_ROOTS[modality]
        if not root.is_dir():
            raise FileNotFoundError(f"Expected {modality} image folder: {root}")
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
            }:
                continue
            relative_path = path.relative_to(PROJECT_ROOT_PATH).as_posix()
            row = manifest.get(relative_path)
            if row is None:
                raise ValueError(f"{relative_path} is missing from the data manifest.")
            if row["modality"] != modality:
                raise ValueError(f"Manifest modality disagrees with folder for {relative_path}.")
            current_hash = _sha256_file(path)
            if current_hash != row["sha256"]:
                raise ValueError(
                    f"Image content changed after manifest generation: {relative_path}."
                )
            samples.append((path, modality_index))
            labels.append(modality_index)
            group_ids.append(current_hash)
            stable_ids.append(row["stable_id"])
        print(f"Validated {sum(label == modality_index for label in labels)} {modality} images.", flush=True)

    if not samples:
        raise ValueError("No CT or MRI images were found in the dataset.")

    dataset = ModalityDataset(samples)
    train_indices, validation_indices, test_indices = _split_indices(
        labels=np.asarray(labels, dtype=np.int64),
        groups=np.asarray(group_ids),
    )
    # Re-check exact content groups, independent of split implementation details.
    split_groups = {
        name: {group_ids[index] for index in indices}
        for name, indices in (
            ("train", train_indices),
            ("validation", validation_indices),
            ("test", test_indices),
        )
    }
    if (
        split_groups["train"] & split_groups["validation"]
        or split_groups["train"] & split_groups["test"]
        or split_groups["validation"] & split_groups["test"]
    ):
        raise RuntimeError("An exact-content group crossed a split boundary.")

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        batch_size=MODALITY_BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices.tolist()),
        batch_size=MODALITY_BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices.tolist()),
        batch_size=MODALITY_BATCH_SIZE,
        shuffle=False,
    )

    split_rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for split_name, indices in (
        ("train", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        counts[split_name] = len(indices)
        for index in indices:
            split_rows.append(
                {
                    "stable_id": stable_ids[index],
                    "content_group_sha256": group_ids[index],
                    "split": split_name,
                    "modality": MODALITY_NAMES[labels[index]],
                }
            )

    return ModalityData(
        dataset=dataset,
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        split_rows=split_rows,
        counts=counts,
        manifest_fingerprint=fingerprint,
    )
