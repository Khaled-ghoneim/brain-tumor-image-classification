"""Train one task/model configuration and record it as an MLflow run."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.config import DEVICE, RANDOM_SEED, TASKS, TRACKING_URI
from src.data import make_loaders
from src.model import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, class_names):
    model.eval()
    truth, predictions = [], []
    with torch.no_grad():
        for images, labels in loader:
            predictions.extend(model(images.to(DEVICE)).argmax(1).cpu().tolist())
            truth.extend(labels.tolist())
    return {
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, average="macro", zero_division=0),
        "classes": class_names,
        "support": np.bincount(truth, minlength=len(class_names)).tolist(),
    }


def train_one(task, model_name="small_cnn", optimizer_name="adam", learning_rate=0.001,
              batch_size=32, epochs=10, dropout=0.2):
    seed_everything(RANDOM_SEED)
    train_loader, val_loader, _, class_names = make_loaders(task, batch_size)
    model = build_model(model_name, len(class_names), dropout).to(DEVICE)
    loss_function = nn.CrossEntropyLoss()
    optimizers = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "sgd": torch.optim.SGD,
    }
    optimizer = optimizers[optimizer_name](model.parameters(), lr=learning_rate)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(task)

    with mlflow.start_run(run_name=f"{model_name}-{optimizer_name}") as run:
        mlflow.log_params({
            "task": task, "model": model_name, "optimizer": optimizer_name,
            "learning_rate": learning_rate, "batch_size": batch_size,
            "epochs": epochs, "dropout": dropout, "image_size": 128,
            "seed": RANDOM_SEED, "device": str(DEVICE),
        })
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = loss_function(model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            metrics = evaluate(model, val_loader, class_names)
            mlflow.log_metrics({"train_loss": total_loss / len(train_loader),
                                "val_accuracy": metrics["accuracy"],
                                "val_macro_f1": metrics["macro_f1"]}, step=epoch + 1)
            print(f"{task} epoch {epoch + 1}/{epochs}: "
                  f"loss={total_loss / len(train_loader):.4f} "
                  f"val_macro_f1={metrics['macro_f1']:.4f}")

        checkpoint = {
            "task": task, "model_name": model_name, "class_names": class_names,
            "model_state": model.cpu().state_dict(), "dropout": dropout,
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "model.pth"
            torch.save(checkpoint, checkpoint_path)
            mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoint")
            metrics_path = Path(directory) / "validation.json"
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
        print(f"MLflow run: {run.info.run_id}")
        return run.info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", choices=("small_cnn", "resnet18"), default="small_cnn")
    parser.add_argument("--optimizer", choices=("adam", "adamw", "sgd"), default="adam")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()
    train_one(args.task, args.model, args.optimizer, args.learning_rate,
              args.batch_size, args.epochs, args.dropout)


if __name__ == "__main__":
    main()
