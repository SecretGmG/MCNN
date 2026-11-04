"""Seven-by-seven territory Go and its single-pass Minecraft policy."""

from __future__ import annotations

from dataclasses import dataclass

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


def _neighbors(position: int) -> tuple[int, ...]:
    row, column = divmod(position, BOARD_SIZE)
    result = []
    if row:
        result.append(position - BOARD_SIZE)
    if row + 1 < BOARD_SIZE:
        result.append(position + BOARD_SIZE)
    if column:
        result.append(position - 1)
    if column + 1 < BOARD_SIZE:
        result.append(position + 1)
    return tuple(result)


NEIGHBORS = tuple(_neighbors(position) for position in range(AREA))


@dataclass
class GoBoard:
    """No-suicide positional-superko Go with territory and prisoner scoring."""

    cells: list[int]
    turn: int = 1
    consecutive_passes: int = 0
    black_prisoners: int = 0
    white_prisoners: int = 0
    history: list[tuple[int, int]] | None = None
    seen: set[tuple[int, ...]] | None = None

    def __init__(self) -> None:
        self.cells = [0] * AREA
        self.turn = 1
        self.consecutive_passes = 0
        self.black_prisoners = 0
        self.white_prisoners = 0
        self.history = []
        self.seen = {tuple(self.cells)}

    def clone(self) -> GoBoard:
        board = GoBoard()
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
            for neighbor in NEIGHBORS[stack.pop()]:
                if state[neighbor] == 0:
                    liberties.add(neighbor)
                elif state[neighbor] == color and neighbor not in stones:
                    stones.add(neighbor)
                    stack.append(neighbor)
        return stones, liberties

    def candidate(self, move: int) -> tuple[list[int], int] | None:
        if move == PASS_MOVE:
            return self.cells.copy(), 0
        if not 0 <= move < AREA or self.cells[move]:
            return None
        state = self.cells.copy()
        state[move] = self.turn
        captured = 0
        for neighbor in NEIGHBORS[move]:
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
        return [move for move in range(POLICY_OUTPUTS) if self.candidate(move)]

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
            self.consecutive_passes + 1 if move == PASS_MOVE else 0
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

    def territory_score(self) -> float:
        black = float(self.black_prisoners)
        white = float(self.white_prisoners) + KOMI
        visited: set[int] = set()
        for position, cell in enumerate(self.cells):
            if cell or position in visited:
                continue
            region = {position}
            borders: set[int] = set()
            stack = [position]
            visited.add(position)
            while stack:
                for neighbor in NEIGHBORS[stack.pop()]:
                    color = self.cells[neighbor]
                    if color:
                        borders.add(color)
                    elif neighbor not in visited:
                        visited.add(neighbor)
                        region.add(neighbor)
                        stack.append(neighbor)
            if borders == {1}:
                black += len(region)
            elif borders == {-1}:
                white += len(region)
        return black - white


@torch.no_grad()
def go_policy(network: MinecraftNetwork, inputs: torch.Tensor) -> torch.Tensor:
    output = network(inputs, mode="exact")
    return output[:, :POLICY_OUTPUTS] * 16 + output[:, POLICY_OUTPUTS:ACTIVE_OUTPUTS]
