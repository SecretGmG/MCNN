"""Add both-color training positions and higher-visit fresh validation labels."""

import json
import random
from pathlib import Path

import numpy as np
from data import BASE, EXTRA, canonical_keys
from mcnn_neural.search.go import Go, GoHeuristic
from teacher import Teacher, move_index, teacher_move


def targets(response, legal):
    mask = np.zeros(26, dtype=bool)
    mask[list(legal)] = True
    prior = np.where(mask, np.maximum(response["policy"], 0), 0)
    prior /= prior.sum()
    visits = np.zeros(26)
    score = np.full(26, np.nan)
    for info in response["moveInfos"]:
        move = move_index(info["move"])
        if mask[move]:
            visits[move] = info["visits"]
            score[move] = info["scoreLead"]
    searched = visits / visits.sum() if visits.sum() else prior
    mixed = 0.9 * searched + 0.1 * prior
    active = visits > 0
    vote = np.zeros(26)
    vote[active] = (
        np.exp((score[active] - score[active].max()) / 2) * visits[active] ** 0.35
    )
    policy = 0.65 * vote / vote.sum() + 0.35 * mixed
    return prior, mixed, policy, mask, float(response["rootInfo"]["scoreLead"])


def save(path, rows):
    keys = (
        "x",
        "prior",
        "search",
        "score_policy",
        "legal",
        "margin",
        "game_id",
        "turn",
    )
    arrays = {key: np.asarray([row[i] for row in rows]) for i, key in enumerate(keys)}
    np.savez_compressed(path, **arrays)


def collect(root):
    game = Go()
    heuristic = GoHeuristic(game)
    roots = json.loads((root / "validation_roots.json").read_text())
    test = json.loads((root / "test_roots.json").read_text())
    forbidden = {int(row["feature_key"]) for row in (*roots, *test)}
    for path in (BASE, EXTRA):
        with np.load(path) as source:
            forbidden.update(
                map(int, canonical_keys(source["x"][source["split"] != 0]))
            )
    rows = []
    seen = set()
    serial = 0

    def fresh():
        nonlocal serial
        item = {
            "id": serial,
            "state": game.initial(),
            "moves": [],
            "rng": random.Random(199621 + serial),
        }
        serial += 1
        return item

    slots = [fresh() for _ in range(8)]
    with Teacher(log=root / "support_teacher.log") as engine:
        replies = engine.run([row["moves"] for row in roots], 64)
        valid = []
        for record, response in zip(roots, replies, strict=True):
            state = game.replay(record["moves"])
            labels = targets(response, game.legal_moves(state))
            valid.append((game.features(state), *labels, record["game_id"], state.turn))
        save(root / "fresh_validation.npz", valid)
        (root / "validation_teacher.json").write_text(json.dumps(replies) + "\n")
        while len(rows) < 4000:
            for i, slot in enumerate(slots):
                if slot["state"].passes >= 2 or len(slot["moves"]) >= 90:
                    slots[i] = fresh()
            replies = engine.run([s["moves"] for s in slots], 8)
            for slot, response in zip(slots, replies, strict=True):
                state = slot["state"]
                legal = game.legal_moves(state)
                x = game.features(state)
                key = int(canonical_keys(np.asarray([x], dtype=np.uint8))[0])
                if key not in forbidden and key not in seen:
                    seen.add(key)
                    labels = targets(response, legal)
                    rows.append((x, *labels, -100000 - slot["id"], state.turn))
                    if len(rows) % 250 == 0:
                        print(
                            "two-sided support", len(rows), "games", serial, flush=True
                        )
                coin = slot["rng"].random()
                if len(slot["moves"]) < 6 and coin < 0.45:
                    move = slot["rng"].choice([m for m in legal if m != 25] or legal)
                elif coin < 0.65:
                    move = teacher_move(response, legal)
                elif coin < 0.90:
                    scores = heuristic.evaluate([state])[0].policy
                    move = max(legal, key=lambda m: (scores[m], -m))
                else:
                    move = slot["rng"].choice([m for m in legal if m != 25] or legal)
                slot["state"] = game.play(state, move)
                slot["moves"].append(move)
                if len(rows) >= 4000:
                    break
    save(root / "two_sided.npz", rows)
    counts = {str(turn): sum(row[-1] == turn for row in rows) for turn in (-1, 1)}
    audit = {
        "positions": len(rows),
        "games": serial,
        "mover_counts": counts,
        "teacher_visits": 8,
        "fresh_validation_positions": len(valid),
        "fresh_validation_visits": 64,
        "forbidden_feature_overlap": 0,
        "seed": 199621,
    }
    (root / "support_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    collect(Path(__file__).parent)
