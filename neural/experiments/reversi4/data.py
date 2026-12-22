"""Complete exact labels, grouped symmetry splits and on-the-fly augmentation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from mcnn_neural.search.reversi_oracle import MAPS, BitReversi, BitState, ReversiOracle

MAP_ARRAY = np.asarray([(*mapping, 16) for mapping in MAPS])
INVERSE = torch.tensor(np.argsort(MAP_ARRAY, axis=1))


def generate(path: Path):
    oracle = ReversiOracle()
    game = BitReversi()
    initial = game.initial()
    initial_value = oracle.value(initial.own, initial.other)
    records = []
    for (own, other), value in sorted(oracle.table.copy().items()):
        q = oracle.action_values(own, other)
        if not q:
            continue
        digest = int.from_bytes(
            hashlib.blake2b(
                own.to_bytes(2, "little") + other.to_bytes(2, "little"),
                digest_size=8,
                person=b"reversi4",
            ).digest(),
            "little",
        )
        bucket = digest % 10
        split = 0 if bucket < 8 else bucket - 7
        targets = np.full(17, -127, dtype=np.int8)
        for move, score in q.items():
            targets[move] = score
        records.append((own, other, value, split, targets))
    x = np.asarray(
        [game.features(BitState(own, other)) for own, other, *_ in records],
        dtype=np.uint8,
    )
    q = np.stack([record[4] for record in records])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=x,
        q=q,
        value=np.asarray([r[2] for r in records], dtype=np.int8),
        split=np.asarray([r[3] for r in records], dtype=np.uint8),
        key=np.asarray([r[0] | r[1] << 16 for r in records], dtype=np.uint32),
        empty=16 - x.sum(1),
    )
    summary = {
        "canonical_reachable_states": len(oracle.table),
        "labeled_nonterminal_states": len(x),
        "initial_black_margin": initial_value,
        "split_counts": dict(Counter(int(r[3]) for r in records)),
        "split": "Canonical D4/current-player position hash, 80/10/10. No symmetry orbit crosses a split.",
        "limitation": "Game trajectories and search descendants may cross split boundaries; this is position-generalization, not disjoint subtrees.",
        "objective": "Final occupied-disc margin; empty cells are not awarded to the winner.",
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def read(path, split):
    with np.load(path) as data:
        mask = data["split"] == split
        result = {
            key: torch.from_numpy(data[key][mask].astype(np.int64))
            for key in data.files
        }
    result["legal"] = result["q"] != -127
    result["q"] = result["q"].double() / 16
    result["value"] = result["value"].double() / 16
    return result


def augment(data, ids, generator):
    symmetry = torch.randint(8, (len(ids),), generator=generator)
    order = INVERSE[symmetry]
    positions = order[:, :16]
    features = torch.cat((positions, positions + 16), dim=1)
    return (
        data["x"][ids].gather(1, features),
        data["q"][ids].gather(1, order),
        data["legal"][ids].gather(1, order),
        data["value"][ids],
    )
