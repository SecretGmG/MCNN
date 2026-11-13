"""Small shared utilities for split-safe labeled binary raster datasets."""

import hashlib

import torch

from .discretization import safe_shifts

CLASSES = "0123456789ABCDEF"


def hashes(images):
    array = images.detach().cpu().byte().contiguous().numpy()
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in array]


def deduplicate(images, labels, reserved=()):
    keys = hashes(images)
    owners = {}
    for h, label in zip(keys, labels.tolist()):
        owners.setdefault(h, set()).add(label)
    conflicts = {h for h, values in owners.items() if len(values) > 1}
    seen = set(reserved) | conflicts
    ids = []
    for i, h in enumerate(keys):
        if h not in seen:
            seen.add(h)
            ids.append(i)
    return (
        images[ids],
        labels[ids],
        {
            "duplicate_or_reserved_rows": len(images) - len(ids),
            "conflicting_bitmaps": len(conflicts),
        },
    )


def human_pixels(answers, role):
    rows = [
        r
        for r in answers
        if r["kind"] == "draw" and r["action"] == "save" and r["role"] == role
    ]
    rows += [
        r
        for r in answers
        if role == "train" and r["kind"] == "review" and r["action"] == "label"
    ]
    if not rows:
        return torch.empty(0, 1, 12, 12, dtype=torch.uint8), torch.empty(
            0, dtype=torch.long
        )
    return torch.tensor([r["pixels"] for r in rows], dtype=torch.uint8)[
        :, None
    ], torch.tensor([CLASSES.index(r["label"]) for r in rows])


def shifts(images, labels):
    if not len(images):
        return images, labels
    parts = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            moved, _ = safe_shifts(
                images, torch.full((len(images),), dy), torch.full((len(images),), dx)
            )
            parts.append(moved)
    return torch.cat(parts), labels.repeat(9)
