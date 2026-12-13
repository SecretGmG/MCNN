"""Paths and exact diagnostics shared by the stroke/confidence experiment."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from mcnn_letters.folded_classifier import FoldedClassifier

from .checkpointing import atomic_json_save

LETTERS = Path(__file__).resolve().parents[2]
ROOT = LETTERS / "artifacts/hex12_strokes"
CLASSES = "0123456789ABCDEF"


def save_json(path, value):
    atomic_json_save(value, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predict(path, images):
    model = FoldedClassifier(path, 42.3)
    return (
        torch.cat([model(x) for x in images.split(256)])
        if len(images)
        else torch.empty((0, 16), dtype=torch.long)
    )


def metrics(scores, labels):
    accepted = scores.max(1).values > 0
    positive = labels >= 0
    negative = ~positive
    result = {"total": len(labels), "accepted": int(accepted.sum())}
    if positive.any():
        correct = scores.argmax(1) == labels
        strict = correct & ((scores == scores.max(1, keepdim=True).values).sum(1) == 1)
        result.update(
            positive=int(positive.sum()),
            correct=int((correct & positive & accepted).sum()),
            strict=int((strict & positive & accepted).sum()),
            accuracy=float((correct & accepted)[positive].double().mean()),
            forced_accuracy=float(correct[positive].double().mean()),
            rejected_valid=int((positive & ~accepted).sum()),
        )
    if negative.any():
        result.update(
            negative=int(negative.sum()),
            false_accepts=int((negative & accepted).sum()),
            false_accept_rate=float(accepted[negative].double().mean()),
        )
    return result


def negatives(count, seed):
    """Fixed, mostly unambiguous synthetic rejection controls; no class-dependent filtering."""
    rng = np.random.default_rng(seed)
    rows = []
    families = []
    for i in range(count):
        kind = i % 6
        x = np.zeros((12, 12), dtype=np.uint8)
        if kind == 1:
            x[tuple(rng.integers(0, 12, 2))] = 1
        elif kind == 2:
            for _ in range(int(rng.integers(2, 7))):
                y, c = map(int, rng.integers(0, 12, 2))
                if not x[max(y - 1, 0) : y + 2, max(c - 1, 0) : c + 2].any():
                    x[y, c] = 1
        elif kind == 3:
            a, b = map(int, rng.integers(0, 4, 2))
            h, w = map(int, rng.integers(7, 10, 2))
            x[a : min(a + h, 12), b : min(b + w, 12)] = 1
        elif kind == 4:
            x = (rng.random((12, 12)) < rng.uniform(0.78, 0.98)).astype(np.uint8)
        elif kind == 5:
            y, c = np.indices((12, 12))
            x = ((y + c + int(rng.integers(2))) % 2).astype(np.uint8)
        rows.append(x)
        families.append(
            ("blank", "speck", "scattered", "solid", "dense_noise", "checkerboard")[
                kind
            ]
        )
    return torch.tensor(np.stack(rows))[:, None], families


def separate_training_rasters(data, strokes):
    """Remove cross-source raster matches to every frozen held-out split.

    Writer separation alone cannot prevent identical tiny rasterizations from
    independent writers. Only pixel membership is used here, never predictions.
    The source snapshots and held-out examples remain unchanged.
    """
    heldout = [
        data[key]
        for key in (
            "scan_validation",
            "human_validation",
            "scan_test",
            "personal_check",
            "negative_validation",
            "negative_test",
        )
    ]
    heldout += [
        strokes[key] for key in ("validation", "test", "other_validation", "other_test")
    ]
    heldout += [
        data[k]
        for k in (
            "grid_challenge_validation",
            "grid_challenge_test",
            "frozen_human_validation",
        )
        if k in data
    ]
    reserved = {
        row.tobytes() for split in heldout for row in split["images"].byte().numpy()
    }
    removed = {}
    pools = [
        (data, "train", "scan_train"),
        (data, "grid", "grid_train"),
        (data, "negative_train", "synthetic_train"),
        (strokes, "train", "stroke_train"),
        (strokes, "other_train", "other_train"),
    ]
    for extra in ("grid_supplement_train", "grid_regression_train"):
        if extra in data:
            pools.append((data, extra, extra))
    for owner, key, name in pools:
        split = owner[key]
        keep = [
            i
            for i, row in enumerate(split["images"].byte().numpy())
            if row.tobytes() not in reserved
        ]
        removed[name] = len(split["labels"]) - len(keep)
        cleaned = {"images": split["images"][keep], "labels": split["labels"][keep]}
        if "groups" in split:
            cleaned["groups"] = [split["groups"][i] for i in keep]
        owner[key] = cleaned
    return removed
