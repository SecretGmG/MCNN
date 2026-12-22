"""Fresh, history-complete and corpus-disjoint Go evaluation roots."""

import json
import random
from pathlib import Path

import numpy as np
from data import canonical_keys, reserved_keys
from mcnn_neural.search.go import Go, GoHeuristic
from teacher import Teacher, teacher_move


def collect(root: Path):
    targets = (64, 96)
    records = [[], []]
    seen = reserved_keys()
    game = Go()
    heuristic = GoHeuristic(game)
    serial = 0
    slots = []

    def new():
        nonlocal serial
        item = {
            "id": serial,
            "state": game.initial(),
            "moves": [],
            "count": 0,
            "last": -10,
            "rng": random.Random(77513 + serial),
        }
        serial += 1
        return item

    slots = [new() for _ in range(8)]
    with Teacher(log=root / "collection_teacher.log") as engine:
        while any(len(records[i]) < targets[i] for i in range(2)):
            for i, slot in enumerate(slots):
                if (
                    slot["state"].passes >= 2
                    or len(slot["moves"]) >= 75
                    or len(records[slot["id"] % 2]) >= targets[slot["id"] % 2]
                ):
                    slots[i] = new()
            responses = engine.run([slot["moves"] for slot in slots], 8)
            for slot, response in zip(slots, responses, strict=True):
                state = slot["state"]
                moves = slot["moves"]
                split = slot["id"] % 2
                legal = game.legal_moves(state)
                if (
                    6 <= len(moves) <= 40
                    and len(legal) >= 4
                    and slot["count"] < 3
                    and len(moves) - slot["last"] >= 4
                    and len(records[split]) < targets[split]
                ):
                    key = int(
                        canonical_keys(
                            np.array([game.features(state)], dtype=np.uint8)
                        )[0]
                    )
                    if key not in seen:
                        seen.add(key)
                        slot["count"] += 1
                        slot["last"] = len(moves)
                        records[split].append(
                            {
                                "game_id": slot["id"],
                                "moves": list(moves),
                                "feature_key": key,
                            }
                        )
                        print("roots", *[len(r) for r in records], flush=True)
                coin = slot["rng"].random()
                if len(moves) < 6 and coin < 0.65:
                    move = slot["rng"].choice([m for m in legal if m != 25] or legal)
                elif coin < 0.55:
                    move = teacher_move(response, legal)
                elif coin < 0.90:
                    scores = heuristic.evaluate([state])[0].policy
                    move = max(legal, key=lambda m: (scores[m], -m))
                else:
                    move = slot["rng"].choice([m for m in legal if m != 25] or legal)
                slot["state"] = game.play(state, move)
                moves.append(move)
    for i, name in enumerate(("validation", "test")):
        (root / f"{name}_roots.json").write_text(
            json.dumps(records[i], indent=2) + "\n"
        )
    audit = {
        "counts": list(map(len, records)),
        "seed": 77513,
        "source_games": serial,
        "corpus_observable_overlap": 0,
        "validation_test_feature_overlap": 0,
        "validation_test_game_overlap": len(
            {r["game_id"] for r in records[0]} & {r["game_id"] for r in records[1]}
        ),
        "teacher_visits_during_generation": 8,
        "rules": "positional superko, no suicide, raw area, komi 0",
        "history": "complete actions retained only for real-game replay and teacher requests; search uses seen positions, not speculative move lists",
    }
    (root / "root_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    collect(Path(__file__).parent)
