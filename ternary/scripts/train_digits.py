"""Train and export the exact 12x12 Minecraft digit classifier."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from mcnn.portable import portable_model, save_portable_model
from mcnn.tasks.digits import CLASS_COUNT, GRID_SIZE, build_digit_network
from mcnn.training import clamp_network_, set_quantization_schedule


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def ensure_dataset(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {MNIST_URL} to {path}", flush=True)
    urllib.request.urlretrieve(MNIST_URL, path)


def prepare(images: np.ndarray) -> torch.Tensor:
    values = torch.from_numpy(images).float().unsqueeze(1) / 255.0
    values = F.interpolate(values, (GRID_SIZE, GRID_SIZE), mode="area")
    return (values >= 0.22).float().flatten(1)


def shifted(inputs: torch.Tensor, maximum: int) -> torch.Tensor:
    grid = inputs.view(-1, GRID_SIZE, GRID_SIZE)
    result = torch.zeros_like(grid)
    offsets = torch.randint(-maximum, maximum + 1, (len(grid), 2))
    for index, (dy, dx) in enumerate(offsets.tolist()):
        source_y = slice(max(0, -dy), min(GRID_SIZE, GRID_SIZE - dy))
        source_x = slice(max(0, -dx), min(GRID_SIZE, GRID_SIZE - dx))
        target_y = slice(max(0, dy), min(GRID_SIZE, GRID_SIZE + dy))
        target_x = slice(max(0, dx), min(GRID_SIZE, GRID_SIZE + dx))
        result[index, target_y, target_x] = grid[index, source_y, source_x]
    return result.flatten(1)


@torch.no_grad()
def evaluate(network, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    logits = network(x, mode="exact")[:, :CLASS_COUNT]
    return {
        "accuracy": float((logits.argmax(1) == y).float().mean()),
        "cross_entropy": float(F.cross_entropy(logits, y)),
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    ensure_dataset(args.data)
    data = np.load(args.data)
    train_x = prepare(data["x_train"])
    train_y = torch.from_numpy(data["y_train"]).long()
    validation_x, validation_y = train_x[-5000:], train_y[-5000:]
    train_x, train_y = train_x[:-5000], train_y[:-5000]
    test_x = prepare(data["x_test"])
    test_y = torch.from_numpy(data["y_test"]).long()
    network = build_digit_network()
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=2e-4)
    generator = torch.Generator().manual_seed(args.seed)
    history = []
    best_state = None
    best_accuracy = -1.0
    steps_per_epoch = (len(train_x) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    step = 0
    for epoch in range(args.epochs):
        permutation = torch.randperm(len(train_x), generator=generator)
        network.train()
        for start in range(0, len(train_x), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            draw = float(torch.rand(()))
            if draw < 0.20:
                x = shifted(train_x[indices], 1)
            elif draw < 0.22:
                x = shifted(train_x[indices], 2)
            else:
                x = train_x[indices]
            y = train_y[indices]
            amount = set_quantization_schedule(
                network,
                step / max(total_steps - 1, 1),
                start=0.22,
                finish=0.86,
                hot_temperature=2.5,
                cold_temperature=0.3,
            )
            optimizer.param_groups[0]["lr"] = args.lr * (1.0 - 0.78 * amount)
            optimizer.zero_grad(set_to_none=True)
            logits = network(x, mode="ste")[:, :CLASS_COUNT]
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 3.0)
            optimizer.step()
            clamp_network_(network)
            step += 1
        validation = evaluate(network, validation_x, validation_y)
        row = {"epoch": epoch + 1, "quantization": amount, **validation}
        history.append(row)
        print(json.dumps(row), flush=True)
        if amount >= 0.75 and validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_state = copy.deepcopy(network.state_dict())

    if best_state is not None:
        network.load_state_dict(best_state)
    network.project_().eval()
    train_metrics = evaluate(network, train_x, train_y)
    validation_metrics = evaluate(network, validation_x, validation_y)
    test_metrics = evaluate(network, test_x, test_y)
    timing = network.timing(include_output_handoff=True)
    metrics = {
        "task": "12x12 binary MNIST",
        "seed": args.seed,
        "epochs": args.epochs,
        "train": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "timing": timing,
        "physicality": network.physicality(),
        "history": history,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    network.save(args.output / "model.pt")
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="ascii"
    )
    save_portable_model(
        portable_model(
            network,
            task="digits_12x12",
            metadata={
                "grid_size": GRID_SIZE,
                "classes": list(range(CLASS_COUNT)),
                "timing_seconds": timing["first_result_seconds"],
            },
        ),
        args.app_model,
    )
    print(json.dumps({"train": train_metrics, "test": test_metrics}, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--data", type=Path, default=Path("data/mnist.npz"))
    result.add_argument("--output", type=Path, default=Path("artifacts/digits_12x12"))
    result.add_argument("--app-model", type=Path, default=Path("app/models/digits.json"))
    result.add_argument("--epochs", type=int, default=45)
    result.add_argument("--batch-size", type=int, default=512)
    result.add_argument("--lr", type=float, default=0.003)
    result.add_argument("--seed", type=int, default=29)
    return result


if __name__ == "__main__":
    train(parser().parse_args())

