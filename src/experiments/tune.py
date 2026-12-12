"""Run a small, explicit Cartesian grid and track each fit in MLflow."""

import argparse
from itertools import product
import random

from src.config import TASKS
from src.train import train_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--max-runs", type=int, default=8,
                        help="Cap fits because each configuration trains a full model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    grid = list(product(("small_cnn", "resnet18"), ("adam", "adamw", "sgd"),
                        (0.001, 0.0001), (32, 64), (0.2, 0.4)))
    buckets = {name: [config for config in grid if config[0] == name]
               for name in ("small_cnn", "resnet18")}
    for configurations in buckets.values():
        rng.shuffle(configurations)
    selected = []
    while len(selected) < min(args.max_runs, len(grid)):
        for name in buckets:
            if buckets[name] and len(selected) < args.max_runs:
                selected.append(buckets[name].pop())
    for index, (model, optimizer, rate, batch, dropout) in enumerate(selected):
        print(f"Run {index + 1}/{args.max_runs}: {model}, {optimizer}, "
              f"lr={rate}, batch={batch}, dropout={dropout}")
        train_one(args.task, model, optimizer, rate, batch, args.epochs, dropout)


if __name__ == "__main__":
    main()
