"""Stronger 6x6 labels, student trajectories, and fresh game/orbit-isolated holdouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from data import canonical, orders, training_seed
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.search.reversi_bitboard import BitReversi, Board, NativeTeacher

ROOT = Path(__file__).resolve().parent / "6x6"


def state_from(x):
    return Board(
        sum(int(b) << i for i, b in enumerate(x[:36])),
        sum(int(b) << i for i, b in enumerate(x[36:])),
    )


def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    game = BitReversi(6)
    maps = orders(6)
    rng = random.Random(args.seed)
    oldall, protected, seed = training_seed(ROOT / "data.npz")
    rows = [seed, {}, {}]
    student = RawPolicyValue(ROOT / "models/binary/network.json", game.features)
    actor = NativeTeacher(game, 4, 8, cached=True)
    started = time.monotonic()
    for episode in range(args.games):
        split = 0 if episode % 10 < 8 else episode % 10 - 7
        state = game.initial()
        for ply in range(72):
            legal = game.legal_moves(state)
            if not legal:
                break
            key, x, _ = canonical(game, state, maps)
            allowed = (key not in protected) if split == 0 else (key not in oldall)
            if allowed:
                rows[split].setdefault(key, (x, episode, f"student_mix_{episode % 3}"))
            if len(legal) == 1:
                move = legal[0]
            elif rng.random() < (0.40 if ply < 8 else 0.18):
                move = rng.choice(legal)
            elif episode % 3 == 0 or (episode % 3 == 2 and ply % 2 == 0):
                p = student.evaluate([state])[0]
                move = max(legal, key=lambda m: (p.policy[m], -m))
            else:
                q = actor.q(state)
                best = max(q.values())
                moves = list(q)
                move = rng.choices(
                    moves,
                    weights=np.exp((np.array([q[m] for m in moves]) - best) / 1.5),
                    k=1,
                )[0]
            state = game.play(state, move)
        if (episode + 1) % 100 == 0:
            print(
                "trajectories",
                episode + 1,
                [len(r) for r in rows],
                round(time.monotonic() - started, 1),
                flush=True,
            )
    # Holdout priority removes every shared orbit from the lower-priority split.
    for key in rows[2]:
        rows[1].pop(key, None)
        rows[0].pop(key, None)
    for key in rows[1]:
        rows[0].pop(key, None)
    records = [
        (split, key, *row)
        for split, group in enumerate(rows)
        for key, row in sorted(group.items())
    ]
    # Freeze fresh paired-color game openings before any candidate is trained.
    allkeys = set().union(*(set(group) for group in rows)) | oldall
    opening_groups = {}
    opening_rng = random.Random(args.seed + 100)
    for label, count in (("validation", 16), ("test", 32)):
        openings = []
        seen = set()
        while len(openings) < count:
            state = game.initial()
            moves = []
            for _ in range(8):
                move = opening_rng.choice(game.legal_moves(state))
                moves.append(move)
                state = game.play(state, move)
            key, _, _ = canonical(game, state, maps)
            if key in allkeys or key in seen or game.terminal_value(state) is not None:
                continue
            seen.add(key)
            allkeys.add(key)
            openings.append(moves)
        opening_groups[label] = openings
    (args.output / "openings.json").write_text(
        json.dumps(opening_groups, indent=2) + "\n"
    )
    # The unlabelled manifest is retained for provenance and restart safety.
    np.savez_compressed(
        args.output / "positions.npz",
        x=np.stack([r[2] for r in records]),
        split=np.array([r[0] for r in records], dtype=np.uint8),
        game_id=np.array([r[3] for r in records]),
        source=np.array([r[4] for r in records]),
    )
    if args.prepare_only:
        print("prepared", len(records), "positions", flush=True)
        return
    teacher = NativeTeacher(game, args.depth, 8, cached=True)
    labels = []
    for i, record in enumerate(records):
        state = state_from(record[2])
        q = teacher.q(state)
        target = np.full(37, -1000, dtype=np.float32)
        for move, value in q.items():
            target[move] = value
        labels.append(target)
        if (i + 1) % 1000 == 0:
            print(
                "labels",
                i + 1,
                len(records),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    labels = np.stack(labels)
    x = np.stack([r[2] for r in records])
    np.savez_compressed(
        args.output / "data.npz",
        x=x,
        q=labels,
        value=labels.max(1),
        split=np.array([r[0] for r in records], dtype=np.uint8),
        game_id=np.array([r[3] for r in records]),
        empty=36 - x.sum(1),
    )
    new_games = [
        {r[3] for r in records if r[0] == split and r[3] >= 0} for split in range(3)
    ]
    assert not any(new_games[a] & new_games[b] for a, b in ((0, 1), (0, 2), (1, 2)))
    assert not any(set(rows[a]) & set(rows[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
    summary = {
        "teacher_depth": args.depth,
        "exact_empty": 8,
        "games": args.games,
        "seed": args.seed,
        "positions": len(records),
        "split_counts": [len(g) for g in rows],
        "teacher_sha256": teacher.source_sha256,
        "old_data_sha256": hashlib.sha256((ROOT / "data.npz").read_bytes()).hexdigest(),
        "student_sha256": hashlib.sha256(
            (ROOT / "models/binary/network.json").read_bytes()
        ).hexdigest(),
        "fresh_holdouts": "New source games, disjoint symmetry orbits, all old observed inputs excluded.",
        "training_excludes_old_holdouts": True,
        "fresh_source_game_overlap": 0,
        "orbit_overlap": 0,
        "game_openings": "Fresh eight-ply random openings; root orbits excluded from all retained data and old corpus.",
        "seconds": time.monotonic() - started,
    }
    (args.output / "data.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=800)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261122)
    p.add_argument("--output", type=Path, default=ROOT / "refinement")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    collect(args)
