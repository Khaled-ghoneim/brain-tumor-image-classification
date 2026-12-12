"""Copy a selected MLflow run's checkpoint to the pipeline's stable model path."""

import argparse
import shutil

import mlflow
import torch

from src.config import MODEL_DIR, TASKS, TRACKING_URI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    mlflow.set_tracking_uri(TRACKING_URI)
    source = mlflow.artifacts.download_artifacts(
        run_id=args.run_id, artifact_path="checkpoint/model.pth")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["task"] != args.task:
        raise ValueError(f"Run is for {checkpoint['task']}, not {args.task}")
    destination = MODEL_DIR / args.task / "model.pth"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    print(f"Selected {args.task} checkpoint saved to {destination}")


if __name__ == "__main__":
    main()
