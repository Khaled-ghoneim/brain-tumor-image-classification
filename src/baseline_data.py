"""Dataset loading and exact-content grouped splits for CT/MRI baselines."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.config import BATCH_SIZE, DATA_ROOT, IMAGE_SIZE, PROJECT_ROOT, RANDOM_SEED
from src.dataset import transform
from src.data_audit import _sha256_file


PROJECT_ROOT_PATH = Path(PROJECT_ROOT)
DATA_ROOT_PATH = Path(DATA_ROOT)
MANIFEST_PATH = PROJECT_ROOT_PATH / "docs" / "data_manifest.csv"
SPLIT_POLICY = "two-stage StratifiedGroupKFold; exact SHA-256 groups; 64/16/20 approx"


@dataclass
class ModalityData:
    modality: str
    dataset: datasets.ImageFolder
    class_names: list[str]
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    split_rows: list[dict[str, str]]
    counts: dict[str, int]
    manifest_fingerprint: str


def _read_manifest() -> tuple[dict[str, dict[str, str]], str]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Data manifest not found at {MANIFEST_PATH}. Regenerate it with "
            "`python -m src.data_audit` before training."
        )

    manifest_bytes = MANIFEST_PATH.read_bytes()
    fingerprint = hashlib.sha256(manifest_bytes).hexdigest()
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_path = {row["relative_path"]: row for row in rows}
    return by_path, fingerprint


def _split_indices(labels: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic approximately 64/16/20 grouped partitions."""
    indices = np.arange(len(labels))
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_validation, test = next(outer.split(indices, labels, groups))

    inner = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_SEED + 1
    )
    relative_train, relative_validation = next(
        inner.split(
            train_validation,
            labels[train_validation],
            groups[train_validation],
        )
    )
    train = train_validation[relative_train]
    validation = train_validation[relative_validation]

    parts = {"train": train, "validation": validation, "test": test}
    expected_labels = set(np.unique(labels))
    for name, part in parts.items():
        present_labels = set(labels[part].tolist())
        if present_labels != expected_labels:
            raise ValueError(
                f"The grouped {name} partition has classes {sorted(present_labels)}, "
                f"expected {sorted(expected_labels)}. Review duplicate groups or "
                "supply valid patient/source identifiers before training."
            )

    group_sets = {name: set(groups[part].tolist()) for name, part in parts.items()}
    if (
        group_sets["train"] & group_sets["validation"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["validation"] & group_sets["test"]
    ):
        raise RuntimeError("An exact-content group crossed a split boundary.")

    return train, validation, test


def load_modality_data(modality: str) -> ModalityData:
    modality = modality.upper()
    if modality not in {"CT", "MRI"}:
        raise ValueError("modality must be either CT or MRI")

    folder_name = "Brain Tumor CT scan Images" if modality == "CT" else "Brain Tumor MRI images"
    modality_root = DATA_ROOT_PATH / folder_name
    if not modality_root.is_dir():
        raise FileNotFoundError(f"Expected {modality} image folder: {modality_root}")

    dataset = datasets.ImageFolder(str(modality_root), transform=transform)
    if not dataset.samples:
        raise ValueError(f"No labeled {modality} images found under {modality_root}")
    if dataset.classes != ["Healthy", "Tumor"]:
        raise ValueError(
            f"Expected Healthy/Tumor classes for {modality}, found {dataset.classes}"
        )

    manifest, manifest_fingerprint = _read_manifest()
    group_ids: list[str] = []
    stable_ids: list[str] = []
    labels: list[int] = []
    for path, label_index in dataset.samples:
        absolute_path = Path(path)
        relative_path = absolute_path.relative_to(PROJECT_ROOT_PATH).as_posix()
        row = manifest.get(relative_path)
        if row is None:
            raise ValueError(
                f"{relative_path} is missing from the data manifest. "
                "Regenerate the manifest before training."
            )
        expected_label = dataset.classes[label_index]
        if row["modality"] != modality or row["label"] != expected_label:
            raise ValueError(f"Manifest labels disagree with folder labels for {relative_path}")

        current_hash = _sha256_file(absolute_path)
        if current_hash != row["sha256"]:
            raise ValueError(
                f"Image content changed after the manifest was generated: {relative_path}. "
                "Regenerate the manifest before training."
            )
        group_ids.append(current_hash)
        stable_ids.append(row["stable_id"])
        labels.append(label_index)

    label_array = np.asarray(labels, dtype=np.int64)
    group_array = np.asarray(group_ids)
    train_indices, validation_indices, test_indices = _split_indices(
        label_array, group_array
    )

    loader_generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices.tolist()), batch_size=BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices.tolist()), batch_size=BATCH_SIZE, shuffle=False
    )

    split_rows: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for split_name, split_indices in (
        ("train", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        counts[split_name] = len(split_indices)
        for index in split_indices:
            split_rows.append(
                {
                    "stable_id": stable_ids[index],
                    "content_group_sha256": group_ids[index],
                    "split": split_name,
                    "label": dataset.classes[label_array[index]],
                    "modality": modality,
                }
            )

    return ModalityData(
        modality=modality,
        dataset=dataset,
        class_names=list(dataset.classes),
        train_loader=train_loader,
        validation_loader=validation_loader,
        test_loader=test_loader,
        split_rows=split_rows,
        counts=counts,
        manifest_fingerprint=manifest_fingerprint,
    )
