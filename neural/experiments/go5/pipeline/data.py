"""Reuse the retained Go teacher corpus with strict observable-state isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
BASE = ROOT.parent / "data/go5_100000.npz"
EXTRA = ROOT.parent / "data/go5_student_12000.npz"
GRID = np.arange(25).reshape(5, 5)
SYMMETRIES = np.stack(
    [
        np.rot90(np.fliplr(GRID) if flip else GRID, rotation).ravel()
        for flip in (False, True)
        for rotation in range(4)
    ]
)
ACTIONS = torch.tensor(np.concatenate((SYMMETRIES, np.full((8, 1), 25)), axis=1))


def canonical_keys(x):
    weights = np.uint64(1) << np.arange(25, dtype=np.uint64)
    result = np.full(len(x), np.iinfo(np.uint64).max, dtype=np.uint64)
    for order in SYMMETRIES:
        own = np.asarray(x[:, order], dtype=np.uint64) @ weights
        other = np.asarray(x[:, order + 25], dtype=np.uint64) @ weights
        key = (
            own
            | (other << np.uint64(25))
            | (x[:, 50].astype(np.uint64) << np.uint64(50))
        )
        result = np.minimum(result, key)
    return result


def prepare():
    with np.load(BASE) as source:
        x = source["x"]
        splits = source["split"]
        keys = canonical_keys(x)
        games = [set(source["game_id"][splits == split]) for split in range(3)]
        assert not any(games[i] & games[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        held = np.unique(keys[splits != 0])
        masks = [
            ((splits == 0) & ~np.isin(keys, held)),
            splits == 1,
            (splits == 2) & ~np.isin(keys, np.unique(keys[splits == 1])),
        ]
        arrays = []
        for mask in masks:
            arrays.append(
                {
                    name: source[name][mask].copy()
                    for name in (
                        "x",
                        "prior",
                        "search",
                        "score_policy",
                        "legal",
                        "margin",
                    )
                }
            )
        stats = {
            "base_split_rows": [int(m.sum()) for m in masks],
            "removed_train_observable_overlap": int(((splits == 0) & ~masks[0]).sum()),
            "game_disjoint": True,
            "symmetry_grouped_observable_filter": True,
        }
    if EXTRA.exists():
        with np.load(EXTRA) as extra:
            extra_keys = canonical_keys(extra["x"])
            allowed = (extra["split"] == 0) & ~np.isin(extra_keys, held)
            for name in arrays[0]:
                arrays[0][name] = np.concatenate(
                    (arrays[0][name], extra[name][allowed]), axis=0
                )
            stats["extra_training_rows"] = int(allowed.sum())
    domains = [np.zeros(len(array["x"]), dtype=bool) for array in arrays]
    supplement = ROOT / "two_sided.npz"
    if supplement.exists():
        with np.load(supplement) as source:
            fresh_keys = canonical_keys(source["x"])
            forbidden = set(map(int, held))
            for name in ("validation_roots.json", "test_roots.json"):
                if (ROOT / name).exists():
                    forbidden.update(
                        row["feature_key"]
                        for row in json.loads((ROOT / name).read_text())
                    )
            allowed = ~np.isin(fresh_keys, np.asarray(list(forbidden), dtype=np.uint64))
            for name in arrays[0]:
                arrays[0][name] = np.concatenate(
                    (arrays[0][name], source[name][allowed])
                )
            domains[0] = np.concatenate(
                (domains[0], np.ones(int(allowed.sum()), dtype=bool))
            )
            stats["two_sided_training_rows"] = int(allowed.sum())
            stats["two_sided_removed_overlap"] = int((~allowed).sum())
    fresh_valid = ROOT / "fresh_validation.npz"
    if fresh_valid.exists():
        with np.load(fresh_valid) as source:
            for name in arrays[1]:
                arrays[1][name] = np.concatenate((arrays[1][name], source[name]))
            domains[1] = np.concatenate(
                (domains[1], np.ones(len(source["x"]), dtype=bool))
            )
            stats["fresh_validation_rows"] = len(source["x"])
    tensor_data = []
    for array, domain in zip(arrays, domains, strict=True):
        target = 0.65 * array["score_policy"] + 0.35 * array["prior"]
        target *= array["legal"]
        target /= target.sum(1, keepdims=True)
        tensor_data.append(
            {
                "x": torch.from_numpy(array["x"].astype(np.int64)),
                "policy": torch.from_numpy(target.astype(np.float64)),
                "legal": torch.from_numpy(array["legal"]),
                "value": torch.from_numpy(
                    np.clip(array["margin"], -25, 25).astype(np.float64) / 25
                ),
                "stones": torch.from_numpy(array["x"][:, :50].sum(1).astype(np.int64)),
                "fresh": torch.from_numpy(domain),
            }
        )
    stats["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (BASE, EXTRA, ROOT / "two_sided.npz", ROOT / "fresh_validation.npz")
        if p.exists()
    }
    (ROOT / "data_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    return tensor_data


def reserved_keys():
    keys = []
    for path in (BASE, EXTRA, ROOT / "two_sided.npz"):
        if path.exists():
            with np.load(path) as source:
                keys.extend(map(int, canonical_keys(source["x"])))
    return set(keys)


def augment(data, ids, generator):
    order = ACTIONS[torch.randint(8, (len(ids),), generator=generator)]
    position = order[:, :25]
    x = data["x"][ids].clone()
    x[:, :25] = x[:, :25].gather(1, position)
    x[:, 25:50] = x[:, 25:50].gather(1, position)
    return (
        x,
        data["policy"][ids].gather(1, order),
        data["legal"][ids].gather(1, order),
        data["value"][ids],
    )
