"""Train and evaluate separate exploratory CT and MRI image classifiers.

Run from the project root with ``python -m src.baseline_train``. The local
dataset's patient/source identity and license remain unresolved, so these runs
are exploratory image-level evaluations and are not patient-independent.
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
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)
from torch import nn

from src.baseline_data import SPLIT_POLICY, load_modality_data
from src.config import DEVICE, EPOCHS, IMAGE_SIZE, LR, MODELS_DIR, PROJECT_ROOT
from src.modeling.architectures.cnn import CNN


PATIENCE = 3
EXPERIMENT_NAME = "brain-tumor-modality-baselines"
BASELINE_MODELS_DIR = Path(MODELS_DIR) / "baselines"
PROJECT_ROOT_PATH = Path(PROJECT_ROOT)
TRACKING_DB_PATH = PROJECT_ROOT_PATH / "mlflow.db"


def _code_fingerprint() -> str:
    digest = hashlib.sha256()
    source_paths = [
        PROJECT_ROOT_PATH / "src" / "baseline_data.py",
        PROJECT_ROOT_PATH / "src" / "baseline_train.py",
        PROJECT_ROOT_PATH / "src" / "modeling" / "architectures" / "cnn.py",
        PROJECT_ROOT_PATH / "src" / "dataset.py",
    ]
    for path in source_paths:
        digest.update(path.name.encode("utf-8"))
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


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _run_epoch(model: CNN, loader, optimizer=None) -> tuple[float, float]:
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

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()

    return total_loss / total_items, correct / total_items


def _predict(model: CNN, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_labels: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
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


def _evaluate(class_names: list[str], labels, predictions, probabilities) -> dict:
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(class_names))))
    healthy_index = class_names.index("Healthy")
    tumor_index = class_names.index("Tumor")
    tn = int(matrix[healthy_index, healthy_index])
    fp = int(matrix[healthy_index, tumor_index])
    fn = int(matrix[tumor_index, healthy_index])
    tp = int(matrix[tumor_index, tumor_index])
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "tumor_sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "healthy_specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "macro_precision": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "class_names": class_names,
        "class_support": {
            name: int(np.sum(labels == index)) for index, name in enumerate(class_names)
        },
    }
    if len(np.unique(labels)) == len(class_names):
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities[:, tumor_index]))
    else:
        metrics["roc_auc"] = None
    return metrics


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_split_file(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "stable_id",
                "content_group_sha256",
                "split",
                "label",
                "modality",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def train_modality(modality: str, code_fingerprint: str, git_revision: str) -> None:
    _seed_everything(42)
    data = load_modality_data(modality)
    output_dir = BASELINE_MODELS_DIR / modality.lower()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "cnn_model.pth"
    metadata_path = output_dir / "model_metadata.json"
    report_path = output_dir / "test_report.json"
    split_path = output_dir / "split_manifest.csv"

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{modality.lower()}-cnn"):
        mlflow.set_tags(
            {
                "modality": modality,
                "task": "binary_image_level_classification",
                "evaluation_scope": "exploratory_image_level",
                "patient_source_independent": "false",
                "split_group": "exact_file_sha256",
                "git_revision": git_revision,
                "code_fingerprint_sha256": code_fingerprint,
                "dataset_fingerprint_sha256": data.manifest_fingerprint,
            }
        )
        mlflow.log_params(
            {
                "architecture": "custom_cnn_from_scratch",
                "epochs_max": EPOCHS,
                "early_stopping_patience": PATIENCE,
                "learning_rate": LR,
                "batch_size": data.train_loader.batch_size,
                "seed": 42,
                "image_size": str(IMAGE_SIZE),
                "preprocessing": "grayscale_histogram_equalization_resize_to_128",
                "split_policy": SPLIT_POLICY,
                "class_names": ",".join(data.class_names),
            }
        )
        mlflow.log_metrics({f"samples_{name}": count for name, count in data.counts.items()})

        model = CNN(num_classes=len(data.class_names)).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        best_validation_loss = float("inf")
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(EPOCHS):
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
                f"{modality} epoch {epoch + 1}/{EPOCHS}: "
                f"train_loss={train_loss:.4f} val_loss={validation_loss:.4f} "
                f"val_accuracy={validation_accuracy:.4f}"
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
                if epochs_without_improvement >= PATIENCE:
                    break

        if best_state is None:
            raise RuntimeError(f"No best model checkpoint was produced for {modality}")

        model.load_state_dict(best_state)
        model.to(DEVICE)
        labels, predictions, probabilities = _predict(model, data.test_loader)
        report = _evaluate(data.class_names, labels, predictions, probabilities)
        metadata = {
            "modality": modality,
            "task": "binary_image_level_classification",
            "class_names": data.class_names,
            "image_size": list(IMAGE_SIZE),
            "preprocessing": "grayscale, histogram equalization, resize to 128x128",
            "split_policy": SPLIT_POLICY,
            "patient_source_independent": False,
            "dataset_fingerprint_sha256": data.manifest_fingerprint,
            "code_fingerprint_sha256": code_fingerprint,
            "git_revision": git_revision,
            "seed": 42,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "split_counts": data.counts,
            "limitations": [
                "Patient and file-level source identifiers are unavailable.",
                "Exact duplicate grouping does not prevent patient or near-duplicate leakage.",
                "Dataset license and upstream terms remain unresolved.",
                "Metrics are exploratory image-level results, not clinical performance.",
            ],
        }
        torch.save(best_state, checkpoint_path)
        _write_json(metadata_path, metadata)
        _write_json(report_path, report)
        _write_split_file(split_path, data.split_rows)

        flat_metrics = {
            f"test_{key}": value
            for key, value in report.items()
            if isinstance(value, (int, float)) and value is not None
        }
        mlflow.log_metrics(flat_metrics)
        mlflow.log_artifacts(str(output_dir), artifact_path=f"{modality.lower()}_artifacts")
        print(f"{modality} held-out report: {report}")
        print(f"{modality} artifacts: {output_dir}")


def main() -> None:
    configured_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(
        configured_tracking_uri or f"sqlite:///{TRACKING_DB_PATH}"
    )
    fingerprint = _code_fingerprint()
    revision = _git_revision()
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Git revision: {revision}; code fingerprint: {fingerprint}")
    print(
        "Evaluation limitation: patient/source groups are unknown; "
        "results are exploratory and image-level."
    )
    for modality in ("CT", "MRI"):
        train_modality(modality, fingerprint, revision)


if __name__ == "__main__":
    main()
