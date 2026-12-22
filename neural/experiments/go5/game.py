"""Shared board encoding, exact policy inference, and opponents for 5×5 Go."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from mcnn.tasks.go import GoBoard
from mcnn_neural import Network
from mcnn_neural.folded import binary_stages

SIZE = 5
AREA = SIZE * SIZE
PASS = AREA
MOVES = AREA + 1
INPUTS = 52
OUTPUTS = 28
WHITE = -1
BLACK = 1
RULES = dict(
    ko="POSITIONAL",
    scoring="AREA",
    tax="NONE",
    suicide=False,
    hasButton=False,
    friendlyPassOk=False,
    whiteHandicapBonus="0",
)
_GRID = np.arange(AREA).reshape(SIZE, SIZE)
SYMMETRIES = np.stack(
    [
        np.rot90(np.fliplr(_GRID) if flip else _GRID, rotation).flatten()
        for flip in (False, True)
        for rotation in range(4)
    ]
)


def features(board):
    """Stones relative to the mover, previous opposing pass, and a padding bit."""
    turn = board.turn
    return [
        *(int(color == turn) for color in board.cells),
        *(int(color == -turn) for color in board.cells),
        int(board.consecutive_passes == 1),
        0,
    ]


def move_name(move):
    return "pass" if move == PASS else f"{chr(65 + move % SIZE)}{SIZE - move // SIZE}"


def move_index(name):
    if name.lower() == "pass":
        return PASS
    return (SIZE - int(name[1:])) * SIZE + ord(name[0].upper()) - 65


def query(board, request_id, visits, *, details=True):
    return dict(
        id=str(request_id),
        boardXSize=SIZE,
        boardYSize=SIZE,
        komi=0,
        rules=RULES,
        moves=[
            ["B" if color == BLACK else "W", move_name(move)]
            for color, move in board.history
        ],
        maxVisits=visits,
        includePolicy=details,
        includeOwnership=details,
    )


def legal_mask(legal):
    mask = np.zeros(MOVES, dtype=np.bool_)
    mask[legal] = True
    return mask


def tactical_scores(board, legal, rng):
    saves = {}
    visited = set()
    for pos, color in enumerate(board.cells):
        if color == board.turn and pos not in visited:
            group, liberties = board.group(pos)
            visited.update(group)
            if len(liberties) == 1:
                point = next(iter(liberties))
                saves[point] = saves.get(point, 0) + len(group)
    own = board.turn
    scores = np.full(MOVES, -np.inf)
    for move in legal:
        if move == PASS:
            scores[move] = 0.10
            continue
        state, capture = board.candidate(move)
        adj = board.neighbors[move]
        if not capture and all(board.cells[i] == own for i in adj):
            scores[move] = -3
            continue
        group, liberties = board.group(move, state)
        row, col = divmod(move, SIZE)
        central = min(row, col, SIZE - 1 - row, SIZE - 1 - col)
        contacts = sum(board.cells[p] == -own for p in adj)
        scores[move] = (
            2.9 * capture
            + 1.25 * saves.get(move, 0) * (len(liberties) > 1)
            + 0.13 * contacts
            + 0.15 * min(6, len(liberties))
            + 0.13 * central
            - (2.2 + 0.48 * len(group) if len(liberties) == 1 else 0)
            + rng.random() * 0.14
        )
    if board.consecutive_passes and own * board.raw_area_margin() > 0:
        scores[PASS] = 0.50
    return scores


class Policy:
    """Evaluate the deployed integer thresholds in batches."""

    def __init__(self, path, *, readout="auto"):
        if readout not in ("auto", "hex", "raw", "normalized"):
            raise ValueError("readout must be auto, hex, raw, or normalized")
        self.readout = readout
        self.network = Network.load(Path(path))
        if readout == "auto":
            self.readout = self.network.metadata.get("readout", "hex")
        self.stages = [
            (
                np.asarray(affine.weights, dtype=np.float64).T,
                np.asarray(affine.bias, dtype=np.float64),
                np.asarray(activation.thresholds, dtype=np.float64),
            )
            for affine, activation in binary_stages(self.network)
        ]

    def scores(self, boards):
        return self.predict([features(board) for board in boards])

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        for index, (weight, bias, threshold) in enumerate(self.stages):
            raw = x @ weight + bias
            if index == len(self.stages) - 1 and self.readout != "hex":
                # The folded tail exposes nonnegative buffer strengths.
                x = np.maximum(raw, 0)
                if self.readout == "normalized":
                    scales = self.network.metadata.get("quantization_scales")
                    divisor = np.asarray(scales[-1] if scales else [1.0] * raw.shape[1])
                    x = x / divisor
            else:
                x = (raw[..., None] > threshold).sum(-1)
        return x


def starts(count, seed):
    """Build varied openings shared across all fixed-color matches."""
    rng = random.Random(seed)
    for i in range(count):
        board = GoBoard(SIZE)
        if i == 0:
            yield board
            continue
        for _ in range(2 * (1 + (i % 5)) + (i % 2)):
            available = [m for m in board.legal_moves() if m != PASS]
            if not available:
                break
            if i % 3 == 0 and rng.random() < 0.68:
                choice = int(tactical_scores(board, available, rng).argmax())
            else:
                choice = rng.choice(available)
            board.play(choice)
        yield board
