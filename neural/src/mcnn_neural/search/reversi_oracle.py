"""Exact, symmetry-cached 4x4 Reversi oracle; never used by the playing agent."""

from dataclasses import dataclass
from functools import lru_cache

FULL = (1 << 16) - 1


def shift(bits, direction):
    delta, mask = direction
    return ((bits << delta) if delta > 0 else (bits >> -delta)) & mask


DIRECTIONS = (
    (1, 0xEEEE),
    (-1, 0x7777),
    (4, FULL),
    (-4, FULL),
    (5, 0xEEEE),
    (3, 0x7777),
    (-3, 0xEEEE),
    (-5, 0x7777),
)


def legal_bits(own, other):
    empty = FULL ^ (own | other)
    result = 0
    for direction in DIRECTIONS:
        line = shift(own, direction) & other
        for _ in range(2):
            line |= shift(line, direction) & other
        result |= shift(line, direction) & empty
    return result


def apply_bit(own, other, bit):
    flipped = 0
    for direction in DIRECTIONS:
        ray = shift(bit, direction)
        line = 0
        while ray & other:
            line |= ray
            ray = shift(ray, direction)
        if ray & own:
            flipped |= line
    return other ^ flipped, own | bit | flipped  # Opponent moves next.


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def symmetry_maps():
    result = []
    for reflect in (False, True):
        for rotations in range(4):
            mapping = []
            for index in range(16):
                r, c = divmod(index, 4)
                if reflect:
                    c = 3 - c
                for _ in range(rotations):
                    r, c = c, 3 - r
                mapping.append(4 * r + c)
            result.append(tuple(mapping))
    return tuple(result)


MAPS = symmetry_maps()


def transform(mask, mapping):
    return sum(1 << mapping[bit.bit_length() - 1] for bit in bits(mask))


# 8 * 256 short lookups avoid a large per-position symmetry cache.
LOOKUPS = tuple(
    (
        tuple(transform(x, m) for x in range(256)),
        tuple(transform(x << 8, m) for x in range(256)),
    )
    for m in MAPS
)


def canonical(own, other):
    return min(
        ((low[own & 255] | high[own >> 8]), (low[other & 255] | high[other >> 8]))
        for low, high in LOOKUPS
    )


def encode(state):
    own = sum(1 << i for i, cell in enumerate(state.cells) if cell == state.turn)
    other = sum(1 << i for i, cell in enumerate(state.cells) if cell == -state.turn)
    return own, other


class ReversiOracle:
    def __init__(self):
        self.table = {}

    def value(self, own, other):
        key = canonical(own, other)
        if key in self.table:
            return self.table[key]
        moves = legal_bits(*key)
        if moves:
            value = max(-self.value(*apply_bit(*key, bit)) for bit in bits(moves))
        elif legal_bits(key[1], key[0]):
            value = -self.value(key[1], key[0])
        else:
            value = key[0].bit_count() - key[1].bit_count()
        self.table[key] = value
        return value

    def action_values(self, own, other):
        moves = legal_bits(own, other)
        if moves:
            return {
                bit.bit_length() - 1: -self.value(*apply_bit(own, other, bit))
                for bit in bits(moves)
            }
        if legal_bits(other, own):
            return {16: -self.value(other, own)}
        return {}


@dataclass(frozen=True, slots=True)
class BitState:
    own: int
    other: int
    turn: int = 1


class BitReversi:
    """Fast exact adapter for repeated software search; same rules as Reversi."""

    def initial(self):
        return BitState((1 << 6) | (1 << 9), (1 << 5) | (1 << 10))

    def player(self, state):
        return state.turn

    @staticmethod
    @lru_cache(maxsize=100000)
    def moves(own, other):
        legal = legal_bits(own, other)
        if legal:
            return tuple(bit.bit_length() - 1 for bit in bits(legal))
        return (16,) if legal_bits(other, own) else ()

    def legal_moves(self, state):
        return self.moves(state.own, state.other)

    def play(self, state, move):
        if move not in self.legal_moves(state):
            raise ValueError("illegal Reversi move")
        own, other = (
            (state.other, state.own)
            if move == 16
            else apply_bit(state.own, state.other, 1 << move)
        )
        return BitState(own, other, -state.turn)

    def terminal_value(self, state):
        return (
            None
            if self.legal_moves(state)
            else (state.own.bit_count() - state.other.bit_count()) / 16
        )

    def features(self, state):
        return [(mask >> i) & 1 for mask in (state.own, state.other) for i in range(16)]
