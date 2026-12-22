"""Seven-by-seven territory Go and its single-pass Minecraft policy."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from ..minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)


BOARD_SIZE = 7
AREA = BOARD_SIZE * BOARD_SIZE
PASS_MOVE = AREA
POLICY_OUTPUTS = AREA + 1
POLICY_PLANES = 2
ACTIVE_OUTPUTS = POLICY_OUTPUTS * POLICY_PLANES
PHYSICAL_WIDTH = 104
KOMI = 7.5


def build_go_network() -> MinecraftNetwork:
    """Build the largest policy that remains below five physical minutes."""
    return MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=PHYSICAL_WIDTH,
            input_max=1,
            initial_weight_std=0.8,
            surrogate_temperature=2.5,
            layers=(
                MinecraftLayerConfig(PHYSICAL_WIDTH, 105, activation_steps=7),
                MinecraftLayerConfig(PHYSICAL_WIDTH, 105, activation_steps=7),
                MinecraftLayerConfig(
                    PHYSICAL_WIDTH,
                    105,
                    activation_steps=15,
                    active_output_size=ACTIVE_OUTPUTS,
                ),
            ),
        )
    )


def _neighbors(position: int, size: int) -> tuple[int, ...]:
    row, column = divmod(position, size)
    result = []
    if row:
        result.append(position - size)
    if row + 1 < size:
        result.append(position + size)
    if column:
        result.append(position - 1)
    if column + 1 < size:
        result.append(position + 1)
    return tuple(result)


@lru_cache(maxsize=None)
def _adjacency(size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(_neighbors(position, size) for position in range(size * size))


NEIGHBORS = _adjacency(BOARD_SIZE)


@dataclass
class GoBoard:
    """Square no-suicide positional-superko Go with area and territory scoring."""

    cells: list[int]
    size: int = BOARD_SIZE
    turn: int = 1
    consecutive_passes: int = 0
    black_prisoners: int = 0
    white_prisoners: int = 0
    history: list[tuple[int, int]] | None = None
    seen: set[tuple[int, ...]] | None = None

    def __init__(self, size: int = BOARD_SIZE) -> None:
        if type(size) is not int or size < 2:
            raise ValueError("board size must be an integer of at least two")
        self.size = size
        self.neighbors = _adjacency(size)
        self.cells = [0] * (size * size)
        self.turn = 1
        self.consecutive_passes = 0
        self.black_prisoners = 0
        self.white_prisoners = 0
        self.history = []
        self.seen = {tuple(self.cells)}

    @property
    def pass_move(self) -> int:
        return len(self.cells)

    def clone(self) -> GoBoard:
        board = GoBoard(self.size)
        board.cells = self.cells.copy()
        board.turn = self.turn
        board.consecutive_passes = self.consecutive_passes
        board.black_prisoners = self.black_prisoners
        board.white_prisoners = self.white_prisoners
        board.history = list(self.history or ())
        board.seen = set(self.seen or ())
        return board

    def group(self, position: int, cells: list[int] | None = None) -> tuple[set[int], set[int]]:
        state = self.cells if cells is None else cells
        color = state[position]
        stones = {position}
        liberties: set[int] = set()
        stack = [position]
        while stack:
            for neighbor in self.neighbors[stack.pop()]:
                if state[neighbor] == 0:
                    liberties.add(neighbor)
                elif state[neighbor] == color and neighbor not in stones:
                    stones.add(neighbor)
                    stack.append(neighbor)
        return stones, liberties

    def candidate(self, move: int) -> tuple[list[int], int] | None:
        if move == self.pass_move:
            return self.cells.copy(), 0
        if not 0 <= move < self.pass_move or self.cells[move]:
            return None
        state = self.cells.copy()
        state[move] = self.turn
        captured = 0
        for neighbor in self.neighbors[move]:
            if state[neighbor] != -self.turn:
                continue
            stones, liberties = self.group(neighbor, state)
            if not liberties:
                captured += len(stones)
                for stone in stones:
                    state[stone] = 0
        if not self.group(move, state)[1] or tuple(state) in (self.seen or set()):
            return None
        return state, captured

    def legal_moves(self) -> list[int]:
        if self.consecutive_passes >= 2:
            return []
        return [move for move in range(self.pass_move + 1) if self.candidate(move)]

    def play(self, move: int) -> None:
        result = self.candidate(move)
        if result is None or self.consecutive_passes >= 2:
            raise ValueError("illegal move")
        state, captured = result
        if self.turn == 1:
            self.black_prisoners += captured
        else:
            self.white_prisoners += captured
        self.cells = state
        self.history = [*(self.history or ()), (self.turn, move)]
        self.seen = {*self.seen, tuple(state)} if self.seen is not None else {tuple(state)}
        self.consecutive_passes = (
            self.consecutive_passes + 1 if move == self.pass_move else 0
        )
        self.turn = -self.turn

    def features(self) -> list[int]:
        own = [int(cell == self.turn) for cell in self.cells]
        opponent = [int(cell == -self.turn) for cell in self.cells]
        own_prisoners = self.black_prisoners if self.turn == 1 else self.white_prisoners
        opponent_prisoners = self.white_prisoners if self.turn == 1 else self.black_prisoners
        lead = own_prisoners - opponent_prisoners
        return [
            *own,
            *opponent,
            int(self.consecutive_passes == 1),
            int(self.turn == 1),
            int(lead >= 1),
            int(lead >= 3),
            int(lead <= -1),
            int(lead <= -3),
        ]

    def ownership(self) -> list[int]:
        """Return stone and single-color region ownership, with neutral points at zero."""
        owners = self.cells.copy()
        visited: set[int] = set()
        for position, cell in enumerate(self.cells):
            if cell or position in visited:
                continue
            region = {position}
            borders: set[int] = set()
            stack = [position]
            visited.add(position)
            while stack:
                for neighbor in self.neighbors[stack.pop()]:
                    color = self.cells[neighbor]
                    if color:
                        borders.add(color)
                    elif neighbor not in visited:
                        visited.add(neighbor)
                        region.add(neighbor)
                        stack.append(neighbor)
            if len(borders) == 1:
                owner = next(iter(borders))
                for point in region:
                    owners[point] = owner
        return owners

    def raw_area_margin(self) -> int:
        """Black minus White area, with live stones counted as placed."""
        return sum(self.ownership())

    def territory_score(self) -> float:
        territory = sum(
            owner
            for owner, color in zip(self.ownership(), self.cells, strict=True)
            if not color
        )
        return self.black_prisoners - self.white_prisoners - KOMI + territory


@torch.no_grad()
def go_policy(network: MinecraftNetwork, inputs: torch.Tensor) -> torch.Tensor:
    output = network(inputs, mode="exact")
    return output[:, :POLICY_OUTPUTS] * 16 + output[:, POLICY_OUTPUTS:ACTIVE_OUTPUTS]
