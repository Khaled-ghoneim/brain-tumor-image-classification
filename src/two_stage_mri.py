"""Train an exploratory two-stage MRI tumor classifier.

Run with ``python -m src.two_stage_mri``. Stage one predicts Healthy/Tumor.
Stage two predicts filename-derived MRI tumor subtype among three recognized
subtype groups; generic ``tumor`` filenames are excluded from stage two.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import mlflow
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.baseline_data import SPLIT_POLICY, _split_indices, load_modality_data
from src.config import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    IMAGE_SIZE,
    LR,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
)
from src.dataset import transform
from src.modeling.architectures.cnn import CNN


TRACKING_URI = f"sqlite:///{Path(PROJECT_ROOT) / 'mlflow.db'}"
EXPERIMENT_ID = "1"
PATIENCE = 3
SUBTYPES = ("glioma", "meningioma", "pituitary")
OUTPUT_DIR = Path(MODELS_DIR) / "two_stage_mri"
MANIFEST_PATH = Path(PROJECT_ROOT) / "docs" / "data_manifest.csv"


class SubtypeDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]]):
        self.rows = rows
        self.class_names = list(SUBTYPES)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = Path(PROJECT_ROOT) / row["relative_path"]
        with Image.open(path) as image:
            tensor = transform(image.convert("RGB"))
        return tensor, self.class_names.index(row["candidate_subtype"])


def _seed_everything() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _read_subtype_rows() -> tuple[list[dict[str, str]], str]:
    raw = MANIFEST_PATH.read_bytes()
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = [
        row for row in rows
        if row["modality"] == "MRI"
        and row["label"] == "Tumor"
        and row["candidate_subtype"] in SUBTYPES
    ]
    observed = {row["candidate_subtype"] for row in selected}
    if observed != set(SUBTYPES):
        raise ValueError(f"Expected subtype labels {SUBTYPES}, found {sorted(observed)}")
    return selected, hashlib.sha256(raw).hexdigest()


def _loaders_for_subtypes():
    rows, fingerprint = _read_subtype_rows()
    class_to_index = {name: index for index, name in enumerate(SUBTYPES)}
    labels = np.asarray([class_to_index[row["candidate_subtype"]] for row in rows])
    groups = np.asarray([row["sha256"] for row in rows])
    train, validation, test = _split_indices(labels, groups)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    dataset = SubtypeDataset(rows)
    loaders = {
        "train": DataLoader(torch.utils.data.Subset(dataset, train.tolist()), batch_size=BATCH_SIZE, shuffle=True, generator=generator),
        "validation": DataLoader(torch.utils.data.Subset(dataset, validation.tolist()), batch_size=BATCH_SIZE, shuffle=False),
        "test": DataLoader(torch.utils.data.Subset(dataset, test.tolist()), batch_size=BATCH_SIZE, shuffle=False),
    }
    counts = {"train": len(train), "validation": len(validation), "test": len(test)}
    split_rows = []
    for split, indices in (("train", train), ("validation", validation), ("test", test)):
        for index in indices:
            row = rows[index]
            split_rows.append({
                "relative_path": row["relative_path"],
                "content_sha256": row["sha256"],
                "subtype": row["candidate_subtype"],
                "split": split,
            })
    return dataset.class_names, loaders, counts, split_rows, fingerprint


def _run_epoch(model, loader, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss = total_correct = total_items = 0
    with torch.enable_grad() if training else torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            size = len(labels)
            total_loss += loss.item() * size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_items += size
    return total_loss / total_items, total_correct / total_items


def _evaluate(model, loader, class_names: list[str]) -> dict:
    model.eval()
    truth, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits, _ = model(images.to(DEVICE))
            truth.extend(labels.numpy().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    matrix = confusion_matrix(truth, predicted, labels=list(range(len(class_names))))
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "class_names": class_names,
        "class_support": {name: int(truth.count(index)) for index, name in enumerate(class_names)},
    }


def _train_stage(name: str, task: str, class_names: list[str], loaders: dict, counts: dict,
                 split_rows: list[dict], dataset_fingerprint: str) -> dict:
    print(f"\n=== Training {name} ===", flush=True)
    print(f"Device: {DEVICE}; classes: {class_names}; split counts: {counts}", flush=True)
    model = CNN(num_classes=len(class_names)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    stale_epochs = 0
    with mlflow.start_run(run_name=f"mri-{name}"):
        mlflow.set_tags({
            "modality": "MRI",
            "task": task,
            "evaluation_scope": "exploratory_image_level",
            "patient_source_independent": "false",
            "split_group": "exact_file_sha256",
            "labels_verified": "false" if task == "filename_derived_subtype_classification" else "folder_labels_only",
        })
        mlflow.log_params({
            "class_names": ",".join(class_names),
            "epochs_max": EPOCHS,
            "early_stopping_patience": PATIENCE,
            "learning_rate": LR,
            "batch_size": BATCH_SIZE,
            "seed": RANDOM_SEED,
            "image_size": str(IMAGE_SIZE),
            "split_policy": SPLIT_POLICY,
            "dataset_fingerprint_sha256": dataset_fingerprint,
        })
        mlflow.log_metrics({f"samples_{key}": value for key, value in counts.items()})
        for epoch in range(EPOCHS):
            train_loss, train_accuracy = _run_epoch(model, loaders["train"], optimizer)
            val_loss, val_accuracy = _run_epoch(model, loaders["validation"])
            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }, step=epoch + 1)
            print(
                f"{name} epoch {epoch + 1}/{EPOCHS} | "
                f"train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
                f"val loss {val_loss:.4f}, acc {val_accuracy:.4f}",
                flush=True,
            )
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch + 1
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= PATIENCE:
                    print(f"Early stopping after epoch {epoch + 1}.", flush=True)
                    break
        if best_state is None:
            raise RuntimeError(f"No checkpoint selected for {name}")
        model.load_state_dict(best_state)
        model.to(DEVICE)
        report = _evaluate(model, loaders["test"], class_names)
        report.update({"best_epoch": best_epoch, "best_validation_loss": best_loss, "split_counts": counts})
        prefix = "presence" if name == "presence" else "subtype"
        torch.save(best_state, OUTPUT_DIR / f"{prefix}_cnn.pth")
        (OUTPUT_DIR / f"{prefix}_test_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with (OUTPUT_DIR / f"{prefix}_split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(split_rows[0]))
            writer.writeheader()
            writer.writerows(split_rows)
        mlflow.log_metrics({"test_accuracy": report["accuracy"], "test_macro_f1": report["macro_f1"], "best_epoch": best_epoch})
        print(f"{name} held-out report: {json.dumps(report)}", flush=True)
        print(f"Saved checkpoint and report in {OUTPUT_DIR}", flush=True)
    return report


def main() -> None:
    _seed_everything()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(experiment_id=EXPERIMENT_ID)
    if str(experiment.experiment_id) != EXPERIMENT_ID:
        raise RuntimeError("Refusing to train outside existing MLflow experiment 1")
    print(f"Tracking URI: {TRACKING_URI}; existing experiment ID: {EXPERIMENT_ID}", flush=True)
    print("Labels limitation: subtype labels come from filenames and are not medically verified.", flush=True)

    presence = load_modality_data("MRI")
    presence_splits = []
    for row in presence.split_rows:
        presence_splits.append({
            "stable_id": row["stable_id"],
            "content_sha256": row["content_group_sha256"],
            "label": row["label"],
            "split": row["split"],
        })
    _train_stage(
        "presence", "binary_tumor_presence", presence.class_names,
        {"train": presence.train_loader, "validation": presence.validation_loader, "test": presence.test_loader},
        presence.counts, presence_splits, presence.manifest_fingerprint,
    )

    class_names, loaders, counts, split_rows, fingerprint = _loaders_for_subtypes()
    _train_stage(
        "subtype", "filename_derived_subtype_classification", class_names,
        loaders, counts, split_rows, fingerprint,
    )
    print("\nTwo-stage MRI training finished. Generic 'tumor' filenames are not in the subtype model.", flush=True)


if __name__ == "__main__":
    main()
