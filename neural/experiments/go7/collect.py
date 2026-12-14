"""Collect 7×7 positions with raw and search-informed KataGo labels."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from games import portable_policy, tactical_policy
from mcnn.tasks.go import POLICY_OUTPUTS, GoBoard

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ternary/scripts"))
from generate_go_data import (
    Game,
    katago_coordinate,
    local_coordinate,
    query,
    sample_move,
)


@dataclass
class Rollout:
    game: Game
    student_color: int | None
    random: random.Random


def targets(response, legal):
    mask = np.zeros(POLICY_OUTPUTS, dtype=bool)
    mask[legal] = True
    raw = np.where(mask, np.maximum(response["policy"], 0), 0).astype(np.float32)
    if raw.sum() <= 0:
        raise ValueError("KataGo returned no prior probability on local legal moves")
    raw /= raw.sum()
    visits = np.zeros_like(raw)
    for info in response["moveInfos"]:
        move = local_coordinate(info["move"])
        if mask[move]:
            visits[move] = info["visits"]
    # The prior preserves probability on legal moves search had no budget to visit.
    search = 0.8 * visits / visits.sum() + 0.2 * raw if visits.sum() else raw.copy()
    return raw, search, mask


def collect(args, process):
    rng = np.random.default_rng(args.seed)
    game_id = 0
    request_id = 0
    student = portable_policy(args.student)

    def new_game():
        nonlocal game_id
        color = (1 if game_id % 2 == 0 else -1) if game_id % 5 == 0 else None
        rollout = Rollout(Game(GoBoard(), [], game_id), color, random.Random(args.seed + game_id))
        game_id += 1
        return rollout

    def positions(limit, split):
        nonlocal request_id
        slots = [new_game() for _ in range(args.parallel)]
        count = 0
        while count < limit:
            active = slots[:limit - count]
            outstanding = {}
            for index, rollout in enumerate(active):
                request = query(rollout.game, request_id, args.visits)
                request.pop("includeOwnership")
                outstanding[request["id"]] = index
                process.stdin.write(json.dumps(request) + "\n")
                request_id += 1
            process.stdin.flush()
            responses = [None] * len(active)
            while outstanding:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError(f"KataGo output closed (status {process.poll()})")
                response = json.loads(line)
                if "error" in response:
                    raise RuntimeError(response)
                if response.get("id") in outstanding and "moveInfos" in response:
                    responses[outstanding.pop(response["id"])] = response

            legal = [item.game.board.legal_moves() for item in active]
            moves = [None] * len(active)
            for policy, use_student in ((student, True), (tactical_policy, False)):
                indices = [
                    i for i, item in enumerate(active)
                    if item.student_color is not None
                    and len(item.game.moves) >= 6
                    and (item.game.board.turn == item.student_color) == use_student
                ]
                if indices:
                    selected = policy([active[i].game.board for i in indices],
                                      [legal[i] for i in indices],
                                      [active[i].random for i in indices])
                    for i, move in zip(indices, selected, strict=True):
                        moves[i] = move

            for i, (rollout, response, available) in enumerate(zip(active, responses, legal, strict=True)):
                game = rollout.game
                raw, search, mask = targets(response, available)
                yield game.board.features(), raw, search, mask, game.game_id, split, rollout.student_color is not None
                move = moves[i]
                if move is None:
                    move = sample_move(search, available, len(game.moves), rng)
                color = "B" if game.board.turn == 1 else "W"
                game.board.play(move)
                game.moves.append([color, katago_coordinate(move)])
                if game.board.consecutive_passes >= 2 or len(game.moves) >= 95:
                    slots[i] = new_game()
                count += 1
                if count % 2000 == 0:
                    print(f"split {split}: {count}/{limit} positions", flush=True)

    columns = ("x", "policy", "search_policy", "legal", "game_id", "split", "student_game")
    dtypes = (np.uint8, np.float32, np.float32, np.bool_, np.int32, np.uint8, np.bool_)
    heldout = [*positions(args.validation, 1), *positions(args.test, 2)]
    training = []
    checkpoints = set(args.positions)
    for row in positions(max(checkpoints), 0):
        training.append(row)
        if len(training) in checkpoints:
            records = zip(*training, strict=True)
            evaluation = zip(*heldout, strict=True)
            data = {
                key: np.concatenate((np.asarray(a, dtype=dtype), np.asarray(b, dtype=dtype)))
                for key, dtype, a, b in zip(columns, dtypes, records, evaluation, strict=True)
            }
            file = args.output / f"go7-{len(training)}.npz"
            pending = file.with_suffix(".pending.npz")
            np.savez_compressed(pending, **data)
            pending.replace(file)
            print(f"{file}: {len(set(data['game_id'][data['split'] == 0]))} training games", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ("katago", "model", "config", "student", "output"):
        parser.add_argument("--" + parameter, type=Path, required=True)
    parser.add_argument("--positions", type=int, nargs="+", default=(14000, 50000, 100000))
    parser.add_argument("--validation", type=int, default=4000)
    parser.add_argument("--test", type=int, default=4000)
    parser.add_argument("--parallel", type=int, default=24)
    parser.add_argument("--visits", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6207)
    args = parser.parse_args()
    if min(*args.positions, args.validation, args.test, args.parallel, args.visits) <= 0:
        parser.error("counts and visits must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "katago.log").open("w") as log:
        with subprocess.Popen(
            [str(args.katago), "analysis", "-model", str(args.model), "-config", str(args.config)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
        ) as process:
            try:
                collect(args, process)
            finally:
                process.terminate()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
