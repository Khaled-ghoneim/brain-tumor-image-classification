"""Train a CT-versus-MRI image-level modality recognizer.

Run with ``python -m src.modality_train``. Exact-content duplicates are grouped
across splits; patient/source independence is not available in this dataset.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from torch import nn

from src.config import DEVICE, IMAGE_SIZE, LR, MODELS_DIR, PROJECT_ROOT
from src.modality_data import MODALITY_BATCH_SIZE, MODALITY_NAMES, load_modality_data
from src.modeling.architectures.modality import ModalityCNN


MAX_EPOCHS = 10
EARLY_STOPPING_PATIENCE = 3
SEED = 42
EXPERIMENT_NAME = "brain-scan-modality-recognition"
PROJECT_ROOT_PATH = Path(PROJECT_ROOT)
OUTPUT_DIR = Path(MODELS_DIR) / "modality"
MODEL_PATH = OUTPUT_DIR / "modality_model.pth"
METADATA_PATH = OUTPUT_DIR / "model_metadata.json"
REPORT_PATH = OUTPUT_DIR / "test_report.json"
SPLIT_PATH = OUTPUT_DIR / "split_manifest.csv"


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(model: ModalityCNN, loader, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_items = 0
    correct = 0
    with torch.enable_grad() if training else torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_items += labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / total_items, correct / total_items


def _predict(model: CNN, loader):
    model.eval()
    all_labels = []
    all_predictions = []
    all_probabilities = []
    with torch.no_grad():
        for images, labels in loader:
            logits, _ = model(images.to(DEVICE))
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            all_labels.append(labels.numpy())
            all_predictions.append(probabilities.argmax(axis=1))
            all_probabilities.append(probabilities)
    return (
        np.concatenate(all_labels),
        np.concatenate(all_predictions),
        np.concatenate(all_probabilities),
    )


def _code_fingerprint() -> str:
    digest = hashlib.sha256()
    for relative in (
        "src/modality_data.py",
        "src/modality_train.py",
        "src/modeling/architectures/modality.py",
        "src/dataset.py",
    ):
        path = PROJECT_ROOT_PATH / relative
        digest.update(relative.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT_PATH,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-commits-yet"


def _write_split_manifest(rows: list[dict[str, str]]) -> None:
    with SPLIT_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["stable_id", "content_group_sha256", "split", "modality"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    _seed_everything(SEED)
    data = load_modality_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT_PATH / 'mlflow.db'}")
    )
    mlflow.set_experiment(EXPERIMENT_NAME)
    git_revision = _git_revision()
    code_fingerprint = _code_fingerprint()

    print(f"Device: {DEVICE} (CUDA available: {torch.cuda.is_available()})")
    print(f"Classes: {MODALITY_NAMES}")
    print(f"Split sizes: {data.counts}; grouped by exact image SHA-256")
    print("Limit: patient/source IDs are unknown; evaluation is exploratory.")

    with mlflow.start_run(run_name="ct-vs-mri-cnn"):
        mlflow.set_tags(
            {
                "task": "ct_vs_mri_modality_recognition",
                "evaluation_scope": "exploratory_image_level",
                "patient_source_independent": "false",
                "split_group": "exact_file_sha256",
                "git_revision": git_revision,
                "dataset_fingerprint_sha256": data.manifest_fingerprint,
                "code_fingerprint_sha256": code_fingerprint,
            }
        )
        mlflow.log_params(
            {
                "architecture": "custom_cnn_from_scratch",
                "classes": ",".join(MODALITY_NAMES),
                "image_size": str(IMAGE_SIZE),
                "preprocessing": "grayscale_histogram_equalization_resize_to_128",
                "batch_size": MODALITY_BATCH_SIZE,
                "max_epochs": MAX_EPOCHS,
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "learning_rate": LR,
                "seed": SEED,
                "split_policy": "64/16/20 approximate; exact SHA-256 grouped",
            }
        )
        mlflow.log_metrics({f"samples_{name}": count for name, count in data.counts.items()})

        model = ModalityCNN(num_classes=len(MODALITY_NAMES)).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        best_validation_loss = float("inf")
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(MAX_EPOCHS):
            train_loss, train_accuracy = _run_epoch(model, data.train_loader, optimizer)
            validation_loss, validation_accuracy = _run_epoch(model, data.validation_loader)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                },
                step=epoch + 1,
            )
            print(
                f"Epoch {epoch + 1}/{MAX_EPOCHS}: train_loss={train_loss:.4f} "
                f"train_accuracy={train_accuracy:.4f} "
                f"val_loss={validation_loss:.4f} val_accuracy={validation_accuracy:.4f}"
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                    break

        if best_state is None:
            raise RuntimeError("No best modality checkpoint was produced.")

        model.load_state_dict(best_state)
        model.to(DEVICE)
        labels, predictions, probabilities = _predict(model, data.test_loader)
        report = {
            "accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
            "macro_f1": float(f1_score(labels, predictions, average="macro")),
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "class_names": MODALITY_NAMES,
            "confusion_matrix": confusion_matrix(
                labels, predictions, labels=[0, 1]
            ).tolist(),
            "classification_report": classification_report(
                labels,
                predictions,
                labels=[0, 1],
                target_names=MODALITY_NAMES,
                output_dict=True,
                zero_division=0,
            ),
            "support": {name: int(np.sum(labels == i)) for i, name in enumerate(MODALITY_NAMES)},
            "limitations": [
                "Patient and source identities are unknown; source-independent performance is not established.",
                "Exact duplicate grouping does not prevent near-duplicate or patient leakage.",
                "Softmax scores are not calibrated and do not guarantee out-of-distribution detection.",
                "Metrics are exploratory and not clinical performance.",
            ],
        }
        metadata = {
            "task": "ct_vs_mri_modality_recognition",
            "class_names": MODALITY_NAMES,
            "image_size": list(IMAGE_SIZE),
            "preprocessing": "grayscale, histogram equalization, resize to 128x128",
            "split_policy": "approximate 64/16/20; exact-content SHA-256 groups",
            "patient_source_independent": False,
            "dataset_fingerprint_sha256": data.manifest_fingerprint,
            "code_fingerprint_sha256": code_fingerprint,
            "git_revision": git_revision,
            "seed": SEED,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "split_counts": data.counts,
            "modality_confidence_threshold": 0.70,
            "limitations": report["limitations"],
        }

        torch.save(best_state, MODEL_PATH)
        REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        METADATA_PATH.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        _write_split_manifest(data.split_rows)
        mlflow.log_metrics(
            {
                "test_accuracy": report["accuracy"],
                "test_balanced_accuracy": report["balanced_accuracy"],
                "test_macro_f1": report["macro_f1"],
                "test_log_loss": report["log_loss"],
            }
        )
        mlflow.log_artifacts(str(OUTPUT_DIR), artifact_path="modality_artifacts")

        print(f"Best validation epoch: {best_epoch}")
        print(f"Held-out test report: {json.dumps(report, indent=2)}")
        print(f"Model checkpoint: {MODEL_PATH}")
        print(f"MLflow run: {mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    main()
