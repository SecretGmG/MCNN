"""Balance root mover colors without consulting any candidate model or test score."""

import json
import shutil
from pathlib import Path

import numpy as np
from data import canonical_keys, reserved_keys
from mcnn_neural.search.go import Go, GoHeuristic


def balance(root):
    game = Go()
    heuristic = GoHeuristic(game)
    records = {
        name: json.loads((root / f"{name}_roots.json").read_text())
        for name in ("validation", "test")
    }
    # Preserve the original history labels used for checkpoint validation.
    original = root / "training_validation_roots.json"
    if not original.exists():
        shutil.copy2(root / "validation_roots.json", original)
    old_teacher = root / "validation_teacher.json"
    if (
        old_teacher.exists()
        and not (root / "training_validation_teacher.json").exists()
    ):
        old_teacher.rename(root / "training_validation_teacher.json")
    reserved = reserved_keys()
    with np.load(root / "fresh_validation.npz") as source:
        reserved.update(map(int, canonical_keys(source["x"])))
    reserved.update(row["feature_key"] for group in records.values() for row in group)
    for split, group in records.items():
        for i, record in enumerate(group):
            if i % 2 == 0 or len(record["moves"]) % 2:
                continue
            state = game.replay(record["moves"])
            scores = heuristic.evaluate([state])[0].policy
            for action in sorted(
                game.legal_moves(state), key=lambda m: (-scores[m], m)
            ):
                child = game.play(state, action)
                if len(game.legal_moves(child)) < 4:
                    continue
                key = int(
                    canonical_keys(np.asarray([game.features(child)], dtype=np.uint8))[
                        0
                    ]
                )
                if key in reserved:
                    continue
                reserved.add(key)
                record["moves"].append(action)
                record["feature_key"] = key
                record["mover_balance_action"] = action
                break
            else:
                raise RuntimeError("could not construct an unseen opposite-mover root")
        (root / f"{split}_roots.json").write_text(json.dumps(group, indent=2) + "\n")
    audit = json.loads((root / "root_audit.json").read_text())
    audit["mover_counts"] = {
        name: {
            color: sum(len(r["moves"]) % 2 == parity for r in group)
            for color, parity in (("black", 0), ("white", 1))
        }
        for name, group in records.items()
    }
    audit["mover_balance"] = (
        "One deterministic legal heuristic-ranked move appended to alternate roots; no candidate scores or teacher evaluations used; all new input orbits excluded from training/validation data."
    )
    (root / "root_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit["mover_counts"])


if __name__ == "__main__":
    balance(Path(__file__).parent)
