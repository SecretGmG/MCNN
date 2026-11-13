"""Local official EMNIST IDX import, deterministic splits and binary preprocessing."""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import torch

SETS = {
    "letters": ("letters", tuple(chr(65 + i) for i in range(26)), tuple(range(1, 27))),
    "digits": ("digits", tuple(str(i) for i in range(10)), tuple(range(10))),
    "hex": ("byclass", tuple("0123456789ABCDEF"), tuple(range(16))),
    "alnum": (
        "byclass",
        tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        tuple(range(36)),
    ),
}


def _idx(raw, dimensions):
    raw = gzip.decompress(raw)
    header = 4 * (dimensions + 1)
    magic, *shape = struct.unpack(">" + "I" * (dimensions + 1), raw[:header])
    if magic != 0x800 + dimensions or len(raw) - header != __import__("math").prod(
        shape
    ):
        raise ValueError("invalid IDX header or payload length")
    return (
        torch.frombuffer(bytearray(raw[header:]), dtype=torch.uint8)
        .reshape(shape)
        .clone()
    )


def prepare(
    source: Path,
    output: Path,
    charset="letters",
    threshold=127,
    seed=2026,
    validation_fraction=0.1,
    train_per_class=None,
    eval_per_class=None,
):
    """Read gzip.zip or extracted gzip directory. Never download on import."""
    if (
        charset not in SETS
        or not 0 <= threshold < 255
        or not 0 < validation_fraction < 1
    ):
        raise ValueError("invalid character set, threshold or validation fraction")
    for limit in (train_per_class, eval_per_class):
        if limit is not None and limit < 1:
            raise ValueError("sample limits must be positive")
    split_name, classes, source_labels = SETS[charset]
    archive = zipfile.ZipFile(source) if source.is_file() else None
    hashes = {}

    def read(name):
        filename = f"emnist-{split_name}-{name}.gz"
        if archive:
            matches = [n for n in archive.namelist() if n.split("/")[-1] == filename]
            if len(matches) != 1:
                raise ValueError(f"missing/ambiguous archive member {filename}")
            raw = archive.read(matches[0])
        else:
            raw = (source / filename).read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        return raw

    pools = {}
    try:
        for name in ("train", "test"):
            x = _idx(read(f"{name}-images-idx3-ubyte"), 3)
            labels = _idx(read(f"{name}-labels-idx1-ubyte"), 1).long()
            if len(x) != len(labels) or tuple(x.shape[1:]) != (28, 28):
                raise ValueError("invalid EMNIST image/label dimensions")
            mask = torch.zeros(len(labels), dtype=torch.bool)
            y = torch.full_like(labels, -1)
            for i, label in enumerate(source_labels):
                current = labels == label
                mask |= current
                y[current] = i
            # Raw EMNIST stores the spatial axes transposed relative to upright glyphs.
            pools[name] = {
                "images": (x[mask].transpose(1, 2) > threshold)
                .unsqueeze(1)
                .to(torch.uint8),
                "labels": y[mask],
                "source_ids": torch.arange(len(x))[mask],
            }
    finally:
        if archive:
            archive.close()
    generator = torch.Generator().manual_seed(seed)
    ids = {"train": [], "validation": [], "test": []}
    for c in range(len(classes)):
        source_ids = torch.where(pools["train"]["labels"] == c)[0]
        source_ids = source_ids[torch.randperm(len(source_ids), generator=generator)]
        nval = max(1, int(len(source_ids) * validation_fraction))
        if nval >= len(source_ids):
            raise ValueError("not enough samples per class for train/validation")
        val, train = source_ids[:nval], source_ids[nval:]
        test = torch.where(pools["test"]["labels"] == c)[0]
        test = test[torch.randperm(len(test), generator=generator)]
        ids["train"].append(train[:train_per_class])
        ids["validation"].append(val[:eval_per_class])
        ids["test"].append(test[:eval_per_class])
    splits = {}
    for name, parts in ids.items():
        index = torch.cat(parts)
        index = index[torch.randperm(len(index), generator=generator)]
        pool = pools["test" if name == "test" else "train"]
        splits[name] = {k: v[index] for k, v in pool.items()}
    data = {
        "format": "mcnn.letters.data.v1",
        "classes": list(classes),
        "splits": splits,
        "provenance": {
            "dataset": "EMNIST",
            "charset": charset,
            "seed": seed,
            "threshold": threshold,
            "source_sha256": hashes,
            "orientation": "raw IDX spatial axes transposed",
            "split": "official test retained; stratified validation from official train",
            "train_per_class": train_per_class,
            "eval_per_class": eval_per_class,
            "validation_fraction": validation_fraction,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    (output.with_suffix(".json")).write_text(
        json.dumps(
            {
                "classes": list(classes),
                "provenance": data["provenance"],
                "counts": {k: len(v["labels"]) for k, v in splits.items()},
            },
            indent=2,
        )
        + "\n"
    )
    return data


def select_classes(split, indices):
    """Select source class indices and remap labels to the new class order."""
    labels = split["labels"]
    remapped = torch.full_like(labels, -1)
    for index, source in enumerate(indices):
        remapped[labels == source] = index
    keep = remapped >= 0
    return {
        **{
            key: value[keep]
            if isinstance(value, torch.Tensor)
            and value.ndim
            and len(value) == len(labels)
            else value
            for key, value in split.items()
        },
        "labels": remapped[keep],
    }


def load(path, *, required_splits=("train", "validation", "test")):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "mcnn.letters.data.v1":
        raise ValueError("unsupported dataset")
    if len(data["classes"]) != len(set(data["classes"])) or not data["classes"]:
        raise ValueError("need distinct class names")
    for name in required_splits:
        split = data["splits"][name]
        x, y = split["images"], split["labels"]
        if (
            x.ndim != 4
            or x.shape[1] != 1
            or y.ndim != 1
            or not len(y)
            or len(x) != len(y)
        ):
            raise ValueError("invalid images/labels")
        if (
            not ((x == 0) | (x == 1)).all()
            or not ((y >= 0) & (y < len(data["classes"]))).all()
        ):
            raise ValueError("dataset requires binary pixels and valid class indices")
    return data
