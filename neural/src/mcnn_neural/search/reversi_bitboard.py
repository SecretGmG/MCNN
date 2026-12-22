"""Size-generic bitboard Reversi and an optional bounded native teacher."""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .frontier import Evaluation


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


@dataclass(frozen=True, slots=True)
class Board:
    own: int
    other: int
    turn: int = 1


class BitReversi:
    def __init__(self, size=6):
        if type(size) is not int or size not in (4, 6, 8):
            raise ValueError("bitboard size must be 4, 6 or 8")
        self.size = size
        self.area = size * size
        self.pass_move = self.area
        self.full = (1 << self.area) - 1
        left = sum(1 << (r * size) for r in range(size))
        right = left << (size - 1)
        self.directions = (
            (1, self.full ^ left),
            (-1, self.full ^ right),
            (size, self.full),
            (-size, self.full),
            (size + 1, self.full ^ left),
            (size - 1, self.full ^ right),
            (1 - size, self.full ^ left),
            (-size - 1, self.full ^ right),
        )

        self.legal_bits = lru_cache(maxsize=65536)(self._legal_bits)

    def shift(self, mask, delta, limit):
        return ((mask << delta) if delta > 0 else (mask >> -delta)) & limit

    def _legal_bits(self, own, other):
        result = 0
        for delta, limit in self.directions:
            line = self.shift(own, delta, limit) & other
            for _ in range(self.size - 2):
                line |= self.shift(line, delta, limit) & other
            result |= self.shift(line, delta, limit)
        return result & (self.full ^ (own | other))

    def initial(self):
        lo, hi = self.size // 2 - 1, self.size // 2
        return Board(
            (1 << (lo * self.size + hi)) | (1 << (hi * self.size + lo)),
            (1 << (lo * self.size + lo)) | (1 << (hi * self.size + hi)),
        )

    def player(self, state):
        return state.turn

    def legal_moves(self, state):
        mask = self.legal_bits(state.own, state.other)
        if mask:
            return tuple(b.bit_length() - 1 for b in bits(mask))
        return (self.area,) if self.legal_bits(state.other, state.own) else ()

    def play(self, state, move):
        if move not in self.legal_moves(state):
            raise ValueError("illegal Reversi move")
        if move == self.area:
            return Board(state.other, state.own, -state.turn)
        bit = 1 << move
        flipped = 0
        for delta, limit in self.directions:
            ray = self.shift(bit, delta, limit)
            line = 0
            while ray & state.other:
                line |= ray
                ray = self.shift(ray, delta, limit)
            if ray & state.own:
                flipped |= line
        return Board(state.other ^ flipped, state.own | bit | flipped, -state.turn)

    def terminal_value(self, state):
        return (
            None
            if self.legal_moves(state)
            else (state.own.bit_count() - state.other.bit_count()) / self.area
        )

    def features(self, state):
        return tuple(
            (mask >> i) & 1
            for mask in (state.own, state.other)
            for i in range(self.area)
        )


class NativeTeacher:
    """Fixed-depth alpha-beta, with an exact small-endgame extension.

    All action estimates are from the mover's perspective in disc units.
    Midgame estimates are hand-designed, not an exact oracle or Edax.
    """

    def __init__(self, game, depth=4, exact_empty=8, *, cached=False):
        if type(depth) is not int or depth < 1 or not 0 <= exact_empty <= 12:
            raise ValueError("invalid teacher depth/endgame threshold")
        self.game, self.depth, self.exact_empty = game, depth, exact_empty
        source = Path(__file__).with_name("native") / (
            "reversi_cached.cpp" if cached else "reversi.cpp"
        )
        source_bytes = source.read_bytes()
        if cached:
            source_bytes += source.with_name("reversi.cpp").read_bytes()
        self.source_sha256 = hashlib.sha256(source_bytes).hexdigest()
        tag = self.source_sha256[:16]
        target = Path(tempfile.gettempdir()) / f"mcnn_reversi_{tag}.so"
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix="mcnn_reversi_") as folder:
                compiled = Path(folder) / "engine.so"
                subprocess.run(
                    [
                        "g++",
                        "-std=c++17",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        str(source),
                        "-o",
                        str(compiled),
                    ],
                    check=True,
                )
                compiled.replace(target)
        self.lib = ctypes.CDLL(str(target))
        self.lib.reversi_q.argtypes = [
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.reversi_q.restype = ctypes.c_uint64

    def q(self, state):
        scores = (ctypes.c_double * (self.game.area + 1))()
        self.lib.reversi_q(
            self.game.size, state.own, state.other, self.depth, self.exact_empty, scores
        )
        return {m: scores[m] for m in self.game.legal_moves(state)}

    def evaluate(self, states):
        result = []
        for state in states:
            q = self.q(state)
            policy = [-1000.0] * (self.game.area + 1)
            for move, value in q.items():
                policy[move] = value / self.game.area
            terminal = self.game.terminal_value(state)
            result.append(
                Evaluation(
                    tuple(policy), max(q.values()) / self.game.area if q else terminal
                )
            )
        return result


class WinLossGame:
    """Keep exact rules but use terminal win/draw/loss utility for search."""

    def __init__(self, game):
        self.game = game

    def __getattr__(self, name):
        return getattr(self.game, name)

    def terminal_value(self, state):
        value = self.game.terminal_value(state)
        return None if value is None else float((value > 0) - (value < 0))
