"""Add software-only control agents without changing frozen model choices."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from evaluate import decisions, game_results, states_from
from mcnn_neural.search.reversi_bitboard import BitReversi, NativeTeacher


def run(size, split):
    root = Path(__file__).resolve().parent / f"{size}x{size}"
    path = root / f"evaluation_{split}.json"
    report = json.loads(path.read_text())
    first = next(iter(report["models"].values()))["settings"]["one_shot"]
    game = BitReversi(size)
    groups = states_from(
        root / "data.npz",
        split,
        size,
        first["midgame"]["positions"],
        first["endgame"]["positions"],
    )
    cached = json.loads((root / f"judge_{split}.json").read_text())["labels"]
    labels = {
        k: [{int(m): v for m, v in q.items()} for q in rows]
        for k, rows in cached.items()
    }
    controls = {}
    for name, depth, exact in (("heuristic_depth1", 1, 0), ("teacher_depth4", 4, 8)):
        baseline = NativeTeacher(game, depth, exact)
        controls[name] = {
            k: decisions(game, baseline, states, None, labels[k])
            for k, states in groups.items()
        }
        if "games_vs_depth4" in first:
            count = first["games_vs_depth4"]["games"] // 2
            rng = random.Random(4192)
            starts = []
            for _ in range(count):
                state = game.initial()
                for _ in range(4):
                    state = game.play(state, rng.choice(game.legal_moves(state)))
                starts.append(state)
            controls[name]["games_vs_depth4"] = game_results(
                game, baseline, starts, None, NativeTeacher(game, 4, 8)
            )
    report["baselines"] = controls
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        size,
        split,
        {
            name: row.get("games_vs_depth4", {}).get("score")
            for name, row in controls.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=[6, 8], required=True)
    p.add_argument("--split", type=int, choices=[1, 2], required=True)
    args = p.parse_args()
    run(args.size, args.split)
