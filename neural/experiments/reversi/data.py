"""Collect bounded-search labels, deduplicate symmetry orbits, and split positions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from mcnn_neural.search.reversi_bitboard import BitReversi, NativeTeacher

ROOT = Path(__file__).resolve().parent


def orders(size):
    grid = np.arange(size * size).reshape(size, size)
    return np.asarray(
        [
            np.rot90(np.fliplr(grid) if f else grid, r).ravel()
            for f in (0, 1)
            for r in range(4)
        ]
    )


def canonical(game, state, maps):
    x = np.asarray(game.features(state), dtype=np.uint8)
    candidates = [np.concatenate((x[o], x[o + game.area])) for o in maps]
    packed = [np.packbits(c).tobytes() for c in candidates]
    index = min(range(8), key=lambda i: packed[i])
    return packed[index], candidates[index], maps[index]


def training_seed(path):
    """Load each compressed array once, retaining only independent small rows."""
    with np.load(path) as source:
        arrays = {name: source[name] for name in ("x", "split", "game_id")}
    keys = [np.packbits(x).tobytes() for x in arrays["x"]]
    protected = {
        key for key, split in zip(keys, arrays["split"], strict=True) if split != 0
    }
    training = {
        key: (arrays["x"][i].copy(), -int(arrays["game_id"][i]) - 1, "old_train")
        for i, key in enumerate(keys)
        if arrays["split"][i] == 0
    }
    return set(keys), protected, training


def collect(args):
    game = BitReversi(args.size)
    teacher = NativeTeacher(game, args.depth, args.exact_empty)
    rng = random.Random(args.seed)
    maps = orders(args.size)
    records = {}
    started = time.monotonic()
    for episode in range(args.games):
        state = game.initial()
        for ply in range(2 * game.area):
            legal = game.legal_moves(state)
            if not legal:
                break
            key, x, order = canonical(game, state, maps)
            if key not in records:
                q = teacher.q(state)
                scores = np.full(game.area + 1, -1000, dtype=np.float32)
                for m, v in q.items():
                    scores[m] = v
                scores = np.concatenate((scores[order], scores[-1:]))
                digest = int.from_bytes(
                    hashlib.blake2b(
                        key, digest_size=8, person=b"reversi_large"
                    ).digest(),
                    "little",
                )
                bucket = digest % 10
                split = 0 if bucket < 8 else bucket - 7
                records[key] = (
                    x,
                    scores,
                    max(q.values()),
                    split,
                    episode,
                    game.area - (state.own | state.other).bit_count(),
                )
            # Mix teacher trajectories and exploratory choices, avoiding deterministic openings.
            if len(legal) == 1:
                move = legal[0]
            elif rng.random() < (0.50 if ply < 8 else 0.25):
                move = rng.choice(legal)
            else:
                q = teacher.q(state)
                best = max(q.values())
                moves = list(q)
                w = np.exp((np.array([q[m] for m in moves]) - best) / 2.0)
                move = rng.choices(moves, weights=w, k=1)[0]
            state = game.play(state, move)
        if (episode + 1) % 25 == 0:
            print(
                args.size,
                episode + 1,
                len(records),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    rows = list(records.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        x=np.stack([r[0] for r in rows]),
        q=np.stack([r[1] for r in rows]),
        value=np.array([r[2] for r in rows]),
        split=np.array([r[3] for r in rows]),
        game_id=np.array([r[4] for r in rows]),
        empty=np.array([r[5] for r in rows]),
    )
    summary = {
        "size": args.size,
        "games": args.games,
        "positions": len(rows),
        "depth": args.depth,
        "exact_empty": args.exact_empty,
        "seed": args.seed,
        "split_counts": {str(i): sum(r[3] == i for r in rows) for i in range(3)},
        "split": "Canonical mover-relative position hash; no symmetry orbit crosses splits. Trajectories and search descendants may cross splits.",
        "teacher": "Bounded alpha-beta with handcrafted evaluation; exact only when within endgame threshold.",
        "teacher_source_sha256": teacher.source_sha256,
        "seconds": time.monotonic() - started,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=[6, 8], required=True)
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--exact-empty", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.games < 1:
        p.error("games must be positive")
    collect(a)


if __name__ == "__main__":
    main()
