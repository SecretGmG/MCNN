"""Train the fixed 16x16 hexadecimal Minecraft classifier."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from mcnn.hex_model import CLASS_COUNT, HexClassifier
from mcnn.policy_training import (
    clamp_physical_parameters,
    configure_annealing,
    quantization_loss,
)


LABELS = "0123456789ABCDEF"
BITMAP_GLYPHS = (
    ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
)
SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
    "A": "abcefg",
    "B": "cdefg",
    "C": "adef",
    "D": "bcdeg",
    "E": "adefg",
    "F": "aefg",
}


@dataclass(frozen=True)
class TrainConfig:
    train_per_class: int = 1200
    validation_per_class: int = 300
    relaxed_epochs: int = 16
    exact_epochs: int = 40
    batch_size: int = 256
    learning_rate: float = 0.003
    final_learning_rate: float = 0.0002
    quantization_weight: float = 0.02
    seed: int = 16016


def _bitmap_template(label: int) -> np.ndarray:
    return np.asarray(
        [[value == "1" for value in row] for row in BITMAP_GLYPHS[label]],
        dtype=np.uint8,
    )


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = np.minimum(
        (np.arange(height) * image.shape[0] / height).astype(int),
        image.shape[0] - 1,
    )
    columns = np.minimum(
        (np.arange(width) * image.shape[1] / width).astype(int),
        image.shape[1] - 1,
    )
    return image[rows[:, None], columns[None, :]]


def _draw_segment_glyph(label: int, rng: np.random.Generator) -> np.ndarray:
    image = np.zeros((16, 16), dtype=np.uint8)
    thickness = int(rng.integers(1, 3))
    left = int(rng.integers(2, 5))
    right = int(rng.integers(11, 14))
    top = int(rng.integers(1, 4))
    bottom = int(rng.integers(12, 15))
    middle = (top + bottom) // 2

    def horizontal(y: int) -> None:
        image[max(0, y - thickness + 1) : y + 1, left:right + 1] = 1

    def vertical(x: int, y0: int, y1: int) -> None:
        image[y0:y1 + 1, x : min(16, x + thickness)] = 1

    active = SEGMENTS[LABELS[label]]
    if "a" in active:
        horizontal(top)
    if "g" in active:
        horizontal(middle)
    if "d" in active:
        horizontal(bottom)
    if "f" in active:
        vertical(left, top, middle)
    if "b" in active:
        vertical(right, top, middle)
    if "e" in active:
        vertical(left, middle, bottom)
    if "c" in active:
        vertical(right, middle, bottom)
    return image


def _shift_without_wrap(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    shifted = np.zeros_like(image)
    source_y = slice(max(0, -dy), min(16, 16 - dy))
    source_x = slice(max(0, -dx), min(16, 16 - dx))
    target_y = slice(max(0, dy), min(16, 16 + dy))
    target_x = slice(max(0, dx), min(16, 16 + dx))
    shifted[target_y, target_x] = image[source_y, source_x]
    return shifted


def _dilate(image: np.ndarray) -> np.ndarray:
    result = image.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        result |= _shift_without_wrap(image, dy, dx)
    return result


def render_glyph(label: int, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.08:
        image = _draw_segment_glyph(label, rng)
    else:
        source = _bitmap_template(label)
        height = int(rng.integers(11, 16))
        width = int(rng.integers(8, 13))
        glyph = _resize_nearest(source, height, width)
        image = np.zeros((16, 16), dtype=np.uint8)
        y = (16 - height) // 2 + int(rng.integers(-1, 2))
        x = (16 - width) // 2 + int(rng.integers(-1, 2))
        y0, x0 = max(0, y), max(0, x)
        sy0, sx0 = max(0, -y), max(0, -x)
        copy_height = min(height - sy0, 16 - y0)
        copy_width = min(width - sx0, 16 - x0)
        if copy_height > 0 and copy_width > 0:
            image[y0 : y0 + copy_height, x0 : x0 + copy_width] = glyph[
                sy0 : sy0 + copy_height, sx0 : sx0 + copy_width
            ]

    shear = int(rng.integers(-1, 2))
    if shear:
        sheared = np.zeros_like(image)
        for row in range(16):
            offset = round(shear * (row - 7.5) / 15)
            if offset >= 0:
                sheared[row, offset:] = image[row, : 16 - offset]
            else:
                sheared[row, :offset] = image[row, -offset:]
        image = sheared
    if rng.random() < 0.1:
        image = _dilate(image)

    active = np.argwhere(image != 0)
    if len(active):
        remove_count = int(rng.integers(0, min(2, len(active)) + 1))
        if remove_count:
            chosen = rng.choice(len(active), remove_count, replace=False)
            image[tuple(active[chosen].T)] = 0
    add_count = int(rng.integers(0, 2))
    if add_count:
        coordinates = rng.integers(0, 16, size=(add_count, 2))
        image[tuple(coordinates.T)] = 1
    return image


def generate_dataset(per_class: int, seed: int) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for label in range(CLASS_COUNT):
        for _ in range(per_class):
            images.append(render_glyph(label, rng))
            labels.append(label)
    order = rng.permutation(len(images))
    return (
        torch.tensor(np.stack(images)[order], dtype=torch.float32),
        torch.tensor(np.asarray(labels)[order], dtype=torch.long),
    )


@torch.no_grad()
def evaluate(model: HexClassifier, images: Tensor, labels: Tensor) -> dict[str, object]:
    predictions = []
    confusion = torch.zeros(CLASS_COUNT, CLASS_COUNT, dtype=torch.int64)
    for batch in images.split(1024):
        predictions.append(model(batch, mode="exact").argmax(1))
    predicted = torch.cat(predictions)
    for actual, guess in zip(labels, predicted, strict=True):
        confusion[actual, guess] += 1
    return {
        "examples": len(images),
        "accuracy": float((predicted == labels).float().mean()),
        "per_class_accuracy": [
            float(confusion[index, index] / confusion[index].sum().clamp_min(1))
            for index in range(CLASS_COUNT)
        ],
        "confusion": confusion.tolist(),
    }


def train(output_dir: Path, config: TrainConfig) -> tuple[HexClassifier, dict[str, object]]:
    torch.manual_seed(config.seed)
    train_images, train_labels = generate_dataset(config.train_per_class, config.seed)
    validation_images, validation_labels = generate_dataset(
        config.validation_per_class, config.seed + 1
    )
    model = HexClassifier()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=1e-5
    )
    total_epochs = config.relaxed_epochs + config.exact_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, total_epochs, eta_min=config.final_learning_rate
    )
    loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    best_state = copy.deepcopy(model.state_dict())
    best_accuracy = -1.0
    best_epoch = 0
    history = []
    for epoch in range(total_epochs + 1):
        temperature, quantization = configure_annealing(
            model, epoch, config.relaxed_epochs, config.exact_epochs
        )
        if epoch >= config.relaxed_epochs and (epoch % 2 == 0 or epoch == total_epochs):
            metrics = evaluate(model.eval(), validation_images, validation_labels)
            history.append(
                {
                    "epoch": epoch,
                    "temperature": temperature,
                    "quantization": quantization,
                    "accuracy": metrics["accuracy"],
                }
            )
            accuracy = float(metrics["accuracy"])
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        if epoch == total_epochs:
            break
        model.train()
        for images, labels in loader:
            scores = model(images, mode="ste")
            loss = torch.nn.functional.cross_entropy(scores, labels)
            loss = loss + config.quantization_weight * quantization * quantization_loss(model)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            clamp_physical_parameters(model)
        scheduler.step()

    model.load_state_dict(best_state)
    model.project_().eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "model.pt")
    summary: dict[str, object] = {
        "training": asdict(config),
        "selected_epoch": best_epoch,
        "train": evaluate(model, train_images, train_labels),
        "validation": evaluate(model, validation_images, validation_labels),
        "physicality": model.physicality(),
        "timing": model.timing(),
    }
    (output_dir / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return model, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/hex16"))
    parser.add_argument("--train-per-class", type=int, default=TrainConfig.train_per_class)
    parser.add_argument(
        "--validation-per-class",
        type=int,
        default=TrainConfig.validation_per_class,
    )
    parser.add_argument("--relaxed-epochs", type=int, default=TrainConfig.relaxed_epochs)
    parser.add_argument("--exact-epochs", type=int, default=TrainConfig.exact_epochs)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()
    _, summary = train(
        args.output_dir,
        TrainConfig(
            train_per_class=args.train_per_class,
            validation_per_class=args.validation_per_class,
            relaxed_epochs=args.relaxed_epochs,
            exact_epochs=args.exact_epochs,
            seed=args.seed,
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
