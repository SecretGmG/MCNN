"""Exact no-suicide, positional-superko Go for software frontier experiments.

Search slots store position-history hashes, never a list of speculative moves.
This extra history is real state: a bounded board-only hardware port cannot
silently enforce positional superko. Komi is zero; score is raw occupied area.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .frontier import Evaluation

SIZE = 5
AREA = 25
FULL = (1 << AREA) - 1
LEFT = sum(1 << (r * SIZE) for r in range(SIZE))
RIGHT = LEFT << (SIZE - 1)


def neighbors(stones):
    return (
        ((stones << 1) & ~LEFT)
        | ((stones >> 1) & ~RIGHT)
        | (stones << SIZE)
        | (stones >> SIZE)
    ) & FULL


def group(seed, stones):
    result = seed
    while True:
        grown = result | (neighbors(result) & stones)
        if result == grown:
            return result
        result = grown


def bit_indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def position_key(black, white):
    return black | (white << AREA)


@dataclass(frozen=True, slots=True)
class GoState:
    black: int = 0
    white: int = 0
    turn: int = 1
    passes: int = 0
    seen: frozenset[int] = frozenset({0})


@lru_cache(maxsize=32768)
def geometry(black, white, turn):
    own, other = (black, white) if turn == 1 else (white, black)
    result = []
    for move in bit_indices(FULL ^ (own | other)):
        point = 1 << move
        a, b = own | point, other
        adjacent = neighbors(point) & other
        while adjacent:
            seed = adjacent & -adjacent
            stones = group(seed, b)
            adjacent &= ~stones
            if not neighbors(stones) & (FULL ^ (a | b)):
                b &= ~stones
        if not neighbors(group(point, a)) & (FULL ^ (a | b)):
            continue
        new_black, new_white = (a, b) if turn == 1 else (b, a)
        result.append((move, new_black, new_white, position_key(new_black, new_white)))
    return tuple(result)


@lru_cache(maxsize=32768)
def area_margin(black, white):
    score = black.bit_count() - white.bit_count()
    empty = FULL ^ (black | white)
    while empty:
        region = group(empty & -empty, empty)
        empty &= ~region
        border = neighbors(region)
        touches_black = bool(border & black)
        touches_white = bool(border & white)
        if touches_black != touches_white:
            score += region.bit_count() * (1 if touches_black else -1)
    return score


class Go:
    size = SIZE
    pass_move = AREA

    def initial(self):
        return GoState()

    def player(self, state):
        return state.turn

    def legal_moves(self, state):
        if state.passes >= 2:
            return ()
        return (
            *[
                move
                for move, _, _, key in geometry(state.black, state.white, state.turn)
                if key not in state.seen
            ],
            AREA,
        )

    def play(self, state, move):
        if state.passes >= 2:
            raise ValueError("game already ended")
        if move == AREA:
            return GoState(
                state.black, state.white, -state.turn, state.passes + 1, state.seen
            )
        for action, black, white, key in geometry(state.black, state.white, state.turn):
            if action == move and key not in state.seen:
                return GoState(black, white, -state.turn, 0, state.seen | {key})
        raise ValueError("illegal Go move")

    def terminal_value(self, state):
        return (
            state.turn * area_margin(state.black, state.white) / AREA
            if state.passes >= 2
            else None
        )

    def features(self, state):
        own, other = (
            (state.black, state.white)
            if state.turn == 1
            else (state.white, state.black)
        )
        return [
            *((own >> i) & 1 for i in range(AREA)),
            *((other >> i) & 1 for i in range(AREA)),
            int(state.passes == 1),
            0,
        ]

    def feature_key(self, state):
        own, other = (
            (state.black, state.white)
            if state.turn == 1
            else (state.white, state.black)
        )
        return own | (other << AREA) | (int(state.passes == 1) << (2 * AREA))

    def replay(self, moves):
        state = self.initial()
        for move in moves:
            state = self.play(state, move)
        return state


class GoHeuristic:
    """Deterministic capture/save/liberty baseline, not a learned network."""

    def __init__(self, game=None):
        self.game = game or Go()

    def evaluate(self, states):
        predictions = []
        for state in states:
            own, other = (
                (state.black, state.white)
                if state.turn == 1
                else (state.white, state.black)
            )
            empty = FULL ^ (own | other)
            saves = {}
            remaining = own
            while remaining:
                stones = group(remaining & -remaining, own)
                remaining &= ~stones
                liberties = neighbors(stones) & empty
                if liberties.bit_count() == 1:
                    point = liberties.bit_length() - 1
                    saves[point] = saves.get(point, 0) + stones.bit_count()
            legal = set(self.game.legal_moves(state))
            scores = [-1000.0] * (AREA + 1)
            for move, black, white, _ in geometry(state.black, state.white, state.turn):
                if move not in legal:
                    continue
                a, b = (black, white) if state.turn == 1 else (white, black)
                point = 1 << move
                stones = group(point, a)
                liberties = (neighbors(stones) & (FULL ^ (a | b))).bit_count()
                captured = other.bit_count() - b.bit_count()
                adj = neighbors(point)
                if not captured and not adj & ~own:
                    scores[move] = -3.0
                    continue
                row, col = divmod(move, SIZE)
                central = min(row, col, SIZE - 1 - row, SIZE - 1 - col)
                scores[move] = (
                    2.9 * captured
                    + 1.25 * saves.get(move, 0) * (liberties > 1)
                    + 0.13 * (adj & other).bit_count()
                    + 0.15 * min(6, liberties)
                    + 0.13 * central
                    - (2.2 + 0.48 * stones.bit_count() if liberties == 1 else 0)
                )
                scores[move] += (
                    (self.game.feature_key(state) * 1103515245 + move * 12345) % 1009
                ) / 10090
            if AREA in legal:
                scores[AREA] = (
                    0.5
                    if state.passes
                    and state.turn * area_margin(state.black, state.white) > 0
                    else 0.1
                )
            predictions.append(
                Evaluation(
                    tuple(scores),
                    state.turn * area_margin(state.black, state.white) / AREA,
                )
            )
        return predictions
