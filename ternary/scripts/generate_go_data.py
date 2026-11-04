"""Generate diverse 7x7 Japanese-rules games with a local KataGo teacher."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mcnn.tasks.go import AREA, BOARD_SIZE, KOMI, PASS_MOVE, GoBoard


LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def katago_coordinate(move: int) -> str:
    if move == PASS_MOVE:
        return "pass"
    row, column = divmod(move, BOARD_SIZE)
    return f"{LETTERS[column]}{BOARD_SIZE - row}"


def local_coordinate(move: str) -> int:
    if move.lower() == "pass":
        return PASS_MOVE
    column = LETTERS.index(move[0].upper())
    row = BOARD_SIZE - int(move[1:])
    return row * BOARD_SIZE + column


@dataclass
class Game:
    board: GoBoard
    moves: list[list[str]]
    game_id: int


def query(game: Game, query_id: int, visits: int) -> dict[str, object]:
    return {
        "id": str(query_id),
        "moves": game.moves,
        "rules": "japanese",
        "komi": KOMI,
        "boardXSize": BOARD_SIZE,
        "boardYSize": BOARD_SIZE,
        "maxVisits": visits,
        "includePolicy": True,
        "includeOwnership": True,
    }


def sample_move(
    policy: np.ndarray,
    legal: list[int],
    move_number: int,
    rng: np.random.Generator,
) -> int:
    legal_array = np.asarray(legal)
    probability = np.clip(policy[legal_array], 0.0, None)
    temperature = 1.35 if move_number < 24 else 0.9
    probability = np.power(probability + 1e-10, 1.0 / temperature)
    # A small uniform component deliberately reaches positions outside optimal play.
    noise = 0.10 if move_number < 35 else 0.04
    probability = (1.0 - noise) * probability / probability.sum()
    probability += noise / len(probability)
    if move_number < 10 and PASS_MOVE in legal_array:
        probability[legal_array == PASS_MOVE] = 0.0
        probability /= probability.sum()
    return int(rng.choice(legal_array, p=probability))


def generate(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    command = [
        str(args.katago),
        "analysis",
        "-model",
        str(args.model),
        "-config",
        str(args.config),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert process.stdin is not None and process.stdout is not None

    games = [Game(GoBoard(), [], index) for index in range(args.parallel)]
    features: list[list[int]] = []
    policies: list[np.ndarray] = []
    ownerships: list[np.ndarray] = []
    legal_masks: list[np.ndarray] = []
    game_ids: list[int] = []
    query_id = 0
    next_game_id = args.parallel

    try:
        while len(features) < args.positions:
            active = games[: min(len(games), args.positions - len(features))]
            outstanding: dict[str, Game] = {}
            for game in active:
                request = query(game, query_id, args.visits)
                outstanding[str(query_id)] = game
                process.stdin.write(json.dumps(request) + "\n")
                query_id += 1
            process.stdin.flush()

            responses: dict[int, dict[str, object]] = {}
            for _ in outstanding:
                response = json.loads(process.stdout.readline())
                responses[int(response["id"])] = response

            for response_id, response in responses.items():
                game = outstanding[str(response_id)]
                policy = np.asarray(response["policy"], dtype=np.float32)
                ownership = np.asarray(response["ownership"], dtype=np.float32)
                legal = game.board.legal_moves()
                mask = np.zeros(AREA + 1, dtype=np.bool_)
                mask[legal] = True
                target = np.where(mask, np.maximum(policy, 0.0), 0.0)
                target /= target.sum()

                features.append(game.board.features())
                policies.append(target.astype(np.float32))
                ownerships.append(ownership)
                legal_masks.append(mask)
                game_ids.append(game.game_id)

                move = sample_move(
                    policy, legal, len(game.moves), rng
                )
                color = "B" if game.board.turn == 1 else "W"
                game.board.play(move)
                game.moves.append([color, katago_coordinate(move)])
                if game.board.consecutive_passes >= 2 or len(game.moves) >= 95:
                    game.board = GoBoard()
                    game.moves = []
                    game.game_id = next_game_id
                    next_game_id += 1

            if len(features) % 500 < len(active):
                print(f"generated {len(features)}/{args.positions}", flush=True)
    finally:
        process.terminate()
        process.wait(timeout=10)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        x=np.asarray(features, dtype=np.uint8),
        policy=np.asarray(policies, dtype=np.float32),
        ownership=np.asarray(ownerships, dtype=np.float32),
        legal=np.asarray(legal_masks, dtype=np.bool_),
        game_id=np.asarray(game_ids, dtype=np.int32),
    )
    metadata = {
        "format": "mcnn.go_7x7.v1",
        "positions": len(features),
        "games": next_game_id,
        "rules": "Japanese territory, no suicide, positional superko",
        "komi": KOMI,
        "teacher_visits": args.visits,
        "seed": args.seed,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="ascii"
    )
    print(json.dumps(metadata, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--output", type=Path, default=Path("data/go_7x7.npz"))
    result.add_argument("--positions", type=int, default=14000)
    result.add_argument("--parallel", type=int, default=12)
    result.add_argument("--visits", type=int, default=16)
    result.add_argument("--seed", type=int, default=20261104)
    result.add_argument("--katago", type=Path, required=True)
    result.add_argument("--model", type=Path, required=True)
    result.add_argument("--config", type=Path, required=True)
    return result


if __name__ == "__main__":
    generate(parser().parse_args())

