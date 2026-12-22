"""Small exact Reversi rules and an untrained, deterministic demo evaluator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .frontier import Evaluation

DIRECTIONS = tuple((r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c)


@dataclass(frozen=True)
class ReversiState:
    cells: tuple[int, ...]
    turn: int = 1


class Reversi:
    def __init__(self, size: int = 4):
        if type(size) is not int or size < 4 or size % 2:
            raise ValueError("Reversi size must be an even integer of at least four")
        self.size = size
        self.pass_move = size * size

    def initial(self) -> ReversiState:
        cells = [0] * self.pass_move
        lo, hi = self.size // 2 - 1, self.size // 2
        for row, column, color in (
            (lo, lo, -1),
            (hi, hi, -1),
            (lo, hi, 1),
            (hi, lo, 1),
        ):
            cells[row * self.size + column] = color
        return ReversiState(tuple(cells))

    def player(self, state: ReversiState) -> int:
        return state.turn

    def flips(self, state: ReversiState, move: int) -> tuple[int, ...]:
        if not 0 <= move < self.pass_move or state.cells[move]:
            return ()
        row, column = divmod(move, self.size)
        flipped = []
        for dr, dc in DIRECTIONS:
            r, c = row + dr, column + dc
            line = []
            while 0 <= r < self.size and 0 <= c < self.size:
                point = r * self.size + c
                if state.cells[point] == -state.turn:
                    line.append(point)
                else:
                    if state.cells[point] == state.turn:
                        flipped.extend(line)
                    break
                r, c = r + dr, c + dc
        return tuple(flipped)

    def placements(self, state: ReversiState) -> tuple[int, ...]:
        return tuple(move for move in range(self.pass_move) if self.flips(state, move))

    def legal_moves(self, state: ReversiState) -> tuple[int, ...]:
        moves = self.placements(state)
        if moves:
            return moves
        other = ReversiState(state.cells, -state.turn)
        return (self.pass_move,) if self.placements(other) else ()

    def play(self, state: ReversiState, move: int) -> ReversiState:
        if move == self.pass_move:
            if self.legal_moves(state) != (move,):
                raise ValueError("illegal pass")
            return ReversiState(state.cells, -state.turn)
        flipped = self.flips(state, move)
        if not flipped:
            raise ValueError("illegal Reversi move")
        cells = list(state.cells)
        for point in (move, *flipped):
            cells[point] = state.turn
        return ReversiState(tuple(cells), -state.turn)

    def terminal_value(self, state: ReversiState) -> float | None:
        if self.legal_moves(state):
            return None
        return state.turn * sum(state.cells) / self.pass_move

    def features(self, state: ReversiState) -> tuple[int, ...]:
        return tuple(int(cell == state.turn) for cell in state.cells) + tuple(
            int(cell == -state.turn) for cell in state.cells
        )


class ReversiHeuristic:
    """Pluggable policy/value example, NOT a trained or strength-tested model.

    Both the heuristic and exact terminal values use mover-relative disc
    margin divided by board area as their value scale.
    """

    def __init__(self, game: Reversi):
        self.game = game

    def evaluate(self, states: Sequence[ReversiState]) -> list[Evaluation]:
        game = self.game
        n = game.size
        corners = {0, n - 1, n * (n - 1), n * n - 1}
        results = []
        for state in states:
            scores = [-1000.0] * (game.pass_move + 1)
            for move in game.legal_moves(state):
                if move == game.pass_move:
                    scores[move] = 0.0
                else:
                    reply = game.play(state, move)
                    scores[move] = (
                        10 * (move in corners)
                        - len(game.placements(reply))
                        + 0.01 * len(game.flips(state, move))
                    )
            results.append(
                Evaluation(
                    tuple(scores), state.turn * sum(state.cells) / game.pass_move
                )
            )
        return results
