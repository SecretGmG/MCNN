"""Pair colors over fixed openings when evaluating exported 7x7 Go policies."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from features import features_with_atari
from mcnn.tasks.go import (
    AREA,
    BOARD_SIZE,
    NEIGHBORS,
    PASS_MOVE,
    PHYSICAL_WIDTH,
    POLICY_OUTPUTS,
    GoBoard,
)

REPO = Path(__file__).resolve().parents[3]


def portable_policy(path, ensemble=False, tactical_prior=0.0):
    payload = json.loads(path.read_text())
    if "modules" in payload:
        layers = [
            (np.asarray(affine["weights"], dtype=np.float64).T,
             np.asarray(affine["bias"], dtype=np.float64),
             np.asarray(step["thresholds"], dtype=np.float64))
            for affine, step in zip(payload["modules"][::2], payload["modules"][1::2], strict=True)
        ]
        nibbles = payload["metadata"]["score_encoding"] != "hex"
    else:
        layers = [
            (np.asarray(layer["weights"], dtype=np.float64).T, 0,
             np.asarray(layer["thresholds"], dtype=np.float64))
            for layer in payload["layers"]
        ]
        nibbles = True

    atari_inputs = payload.get("metadata", {}).get("atari_inputs", False)
    grid = np.arange(AREA).reshape(BOARD_SIZE, BOARD_SIZE)
    transforms = [
        np.rot90(np.fliplr(grid) if flip else grid, turn).flatten()
        for flip in (False, True) for turn in range(4)
    ] if ensemble else [grid.flatten()]

    def batch(boards, legal, rngs):
        inputs = np.asarray([
            features_with_atari(board) if atari_inputs else board.features()
            for board in boards
        ])
        votes = np.zeros((len(boards), POLICY_OUTPUTS))
        for transform in transforms:
            values = inputs.copy()
            for start in ((0, AREA, PHYSICAL_WIDTH, PHYSICAL_WIDTH + AREA) if atari_inputs else (0, AREA)):
                values[:, start:start + AREA] = inputs[:, start + transform]
            for weight, bias, thresholds in layers:
                values = ((values @ weight + bias)[:, :, None] > thresholds).sum(2)
            scores = values[:, :POLICY_OUTPUTS]
            if nibbles:
                scores = scores * 16 + values[:, POLICY_OUTPUTS:2 * POLICY_OUTPUTS]
            votes[:, :AREA] += scores[:, np.argsort(transform)]
            votes[:, PASS_MOVE] += scores[:, PASS_MOVE]
        if tactical_prior:
            unit = 16 if nibbles else 1
            for score, board, moves, rng in zip(votes, boards, legal, rngs, strict=True):
                for move, prior in tactical_scores(board, moves, rng).items():
                    score[move] += len(transforms) * unit * tactical_prior * prior
        return [
            max(moves, key=lambda move: score[move])
            for moves, score in zip(legal, votes, strict=True)
        ]

    return batch


def random_policy(boards, legal, rngs):
    return [rng.choice(moves) for moves, rng in zip(legal, rngs, strict=True)]


def tactical_scores(board, legal, rng):
    atari = {}
    for stone, color in enumerate(board.cells):
        if color == board.turn and stone not in atari:
            group, liberties = board.group(stone)
            atari.update((p, len(group) if len(liberties) == 1 else 0) for p in group)

    def score(move):
        if move == PASS_MOVE:
            return 0.12
        state, captured = board.candidate(move)
        if not captured and all(board.cells[n] == board.turn for n in NEIGHBORS[move]):
            return -2
        group, liberties = board.group(move, state)
        saves = sum(atari.get(n, 0) for n in NEIGHBORS[move]) if len(liberties) > 1 else 0
        neighbors = NEIGHBORS[move]
        enemy = sum(board.cells[n] == -board.turn for n in neighbors)
        row, col = divmod(move, BOARD_SIZE)
        third_line = min(row, col, BOARD_SIZE - 1 - row, BOARD_SIZE - 1 - col) == 2
        return (3 * captured + 1.2 * saves + .14 * enemy + .11 * min(len(liberties), 6)
                - (1.8 + .5 * len(group) if len(liberties) == 1 else 0)
                + .10 * third_line + rng.random() * .2)

    return {move: score(move) for move in legal}


def tactical_policy(boards, legal, rngs):
    ranks = (tactical_scores(board, moves, rng)
             for board, moves, rng in zip(boards, legal, rngs, strict=True))
    return [max(score, key=score.get) for score in ranks]


@dataclass
class Match:
    board: GoBoard
    challenger: int
    rng: random.Random


def openings(count, seed):
    rng = random.Random(seed)
    boards = [GoBoard()]
    for i in range(1, count):
        board = GoBoard()
        for _ in range(2 + 2 * (i % 4)):
            legal = [p for p in board.legal_moves() if p != PASS_MOVE]
            board.play(rng.choice(legal))
        boards.append(board)
    return boards


def play(left, right, starts, *, max_plies=180):
    matches = [
        Match(board.clone(), color, random.Random(17 + i))
        for i, board in enumerate(starts) for color in (1, -1)
    ]
    for _ in range(max_plies):
        pending = [match for match in matches if match.board.consecutive_passes < 2]
        if not pending:
            break
        left_turn = [m for m in pending if m.board.turn == m.challenger]
        right_turn = [m for m in pending if m.board.turn != m.challenger]
        for group, policy in ((left_turn, left), (right_turn, right)):
            boards = [m.board for m in group]
            moves = policy(boards, [b.legal_moves() for b in boards], [m.rng for m in group]) if group else []
            for board, move in zip(boards, moves, strict=True):
                board.play(move)
    margins = [m.challenger * m.board.territory_score() for m in matches]
    capped = [m.board.consecutive_passes < 2 for m in matches]
    return {
        "wins": sum(score > 0 for score in margins),
        "completed_wins": sum(score > 0 and not cap for score, cap in zip(margins, capped)),
        "games": len(matches),
        "capped": sum(capped),
        "mean_margin": float(np.mean(margins)),
        "mean_plies": float(np.mean([len(m.board.history) for m in matches])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path, default=REPO / "ternary/app/models/go.json")
    parser.add_argument("--symmetry-ensemble", action="store_true")
    parser.add_argument("--tactical-prior", type=float, default=0.0)
    parser.add_argument("--openings", type=int, default=24)
    parser.add_argument("--opening-seed", type=int, default=273)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    starts = openings(args.openings, args.opening_seed)
    baselines = {
        "uniform": random_policy, "tactical": tactical_policy,
        "ternary": portable_policy(args.baseline),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    for file in args.checkpoints:
        name = file.parent.name
        left = portable_policy(file, ensemble=args.symmetry_ensemble, tactical_prior=args.tactical_prior)
        report[name] = {
            opponent: play(left, policy, starts) for opponent, policy in baselines.items()
        }
        print(name, report[name], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
