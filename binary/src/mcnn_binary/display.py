"""Hex digit display with a confidence bar, driven by the argmax tower.

The index X enters a dust line that loses one level per block, so position k is
powered exactly while X > k. A second line above it runs one step ahead. Where the
first one is on and the second one is off, the digit is found. All of this happens
in the same tick for every digit, because dust has no delay.

A column of up to three torches stands at every digit and carries "digit is k"
upwards. Each segment has a collector wire along the columns. A wall torch or a
repeater joins the two where digit k uses the segment, so the truth table can be
read off the machine. Repeaters at the lamps even out the columns' delay.

Digit 0 has its own column in front of the others. It is on while X is zero, unless
the maximum is zero too: then nothing was drawn and the display stays blank.

Coordinates are those of the argmax tower: across, level, away from the outputs.
The panel stands beside the previous layer's wall. One column stays empty between
them, because dust there would feed the wall's comparators. The decoder hides
behind the panel, above the output wall.

Both signals run there from the tower in lines of a comparator, a block, dust and
another block, over and over. The comparator powers the block strongly, so the dust
behind it starts at full strength, and the next comparator reads through the second
block. Nothing is lost, and a signal covers four blocks per redstone tick. The maximum follows the wall's upper edge, the index runs one level lower
beside it. The maximum passes through the panel by powering the block below the
first lamp, the index passes underneath.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

from mcnn_binary.argmax import ArgmaxTower
from mcnn_binary.hardware import (
    Position,
    comparator,
    output_strength,
    redstone_wire,
    repeater,
    wall_torch,
)

SEGMENTS = {
    0: "abcdef",
    1: "bc",
    2: "abdeg",
    3: "abcdg",
    4: "bcfg",
    5: "acdfg",
    6: "acdefg",
    7: "abc",
    8: "abcdefg",
    9: "abcdfg",
    10: "abcefg",
    11: "cdefg",
    12: "adef",
    13: "bcdeg",
    14: "adefg",
    15: "aefg",
}
MAGENTA = "minecraft:magenta_concrete"
BLACK = "minecraft:black_concrete"
LAMP = "minecraft:redstone_lamp"

EAST, WEST, SOUTH, NORTH = (1, 0), (-1, 0), (0, 1), (0, -1)
FACING = {EAST: "east", WEST: "west", SOUTH: "south", NORTH: "north"}
UP = (0, 0)
BACK = {EAST: WEST, WEST: EAST, SOUTH: NORTH, NORTH: SOUTH}

LATENCY_RT = 21
"""From the last row's output comparator to the digit."""

# The panel. Its plane is that of the input screen when the first layer has 16
# inputs more than the last hidden one has neurons, as in 144 -> 128 -> 16.
PLANE = -14
CENTER = -2
LEFT = CENTER + 7  # The bar's first lamp.
BAR = 17
BASE = 20  # The upper row of the lowest segment.

TOP = 3  # Across position of the maximum on the tower's roof and of its line.
INDEX = (5, 16, 5)
MAXIMUM = (TOP, 16, 2)
MAXIMUM_RT = 3
REPLACED = (
    *((4, 15, 6), (4, 15, 7), (4, 14, 7)),
    *((3, 16, z) for z in range(3, 8)),
    *((3, 15, 4), (3, 17, 5), (3, 17, 6), (3, 17, 7)),
)
"""The end of the tower's index ladder and the way of the maximum over its roof."""

# The index runs along LANE, climbs to the decoder and changes over at NODE.
# The decoder stands above the output wall: two dust lines at LINE and the torch
# columns. Digit k = 1..15 stands at NODE - k, digit 0 in front of the joints.
LANE, LINE, COLUMN = 4, 2, 0
FLOOR = 17  # The last wall reaches up to level 15.
NODE = -20
ZERO = NODE + 2


@dataclass(frozen=True)
class Segment:
    side: int  # Of the torch columns. 1 is towards the previous wall.
    step: int  # Height of the collector on the columns, in torches.
    path: str  # From the collector's end to the lamps, "+" climbs, "-" descends.
    lamps: tuple[tuple[int, int], ...]  # Across from the center, level.
    drivers: tuple[tuple[int, int], ...]  # Repeaters behind some of the lamps.


def _bar(side, step, path, level, low):
    lamps = tuple((x, y) for x in range(-2, 3) for y in (low, low + 1))
    return Segment(side, step, path, lamps, tuple((x, level) for x in range(-2, 3)))


def _upright(side, step, path, right, outer):
    """The outer column is shifted towards the middle, which rounds the corners."""
    inner = outer + (1 if outer > BASE + 4 else -1)
    lamps = tuple(
        (right * x, y + d) for x, y in ((4, outer), (3, inner)) for d in (-1, 0, 1)
    )
    # The wire runs at the upper level. One of the repeaters reads the block below.
    upper = max(outer, inner)
    levels = (upper, upper - 1) if outer == upper else (upper - 1, upper)
    return Segment(
        side, step, path, lamps, ((right * 4, levels[0]), (right * 3, levels[1]))
    )


# Named after their place on the panel, seen in tower coordinates.
WIRES = {
    "bottom": _bar(1, 1, "s s w w-", BASE, BASE - 1),
    "middle": _bar(-1, 2, "s s+", BASE + 4, BASE + 4),
    "top": _bar(-1, 3, "w+ s+ e+ e+ s+", BASE + 10, BASE + 9),
    "right low": _upright(1, 2, "s s", 1, BASE + 3),
    "right high": _upright(1, 3, "s+ s+", 1, BASE + 6),
    "left low": _upright(-1, 0, "w w+ w+ s+ s+", -1, BASE + 3),
    "left high": _upright(-1, 1, "n w w+ w+ w+ s+ s+ s+", -1, BASE + 6),
}
NAMES = {"bottom": "d", "middle": "g", "top": "a"}
UPRIGHTS = ("e", "f"), ("c", "b")  # Low and high, right and left.


def segment_names(*, mirrored: bool) -> dict[str, str]:
    """Which segment of the digit each place on the panel shows."""
    right, left = reversed(UPRIGHTS) if mirrored else UPRIGHTS
    uprights = ("right low", "right high", "left low", "left high")
    return {**NAMES, **dict(zip(uprights, (*right, *left), strict=True))}


@dataclass
class _Builder:
    """Places parts with their settled value and puts supports below them."""

    solids: dict[Position, str] = field(default_factory=dict)
    wires: dict[Position, int] = field(default_factory=dict)
    parts: dict[Position, tuple[str, tuple[int, int], int, int]] = field(
        default_factory=dict
    )

    def solid(self, p, state=MAGENTA):
        self.solids.setdefault(p, state)

    def _support(self, p):
        self.solid((p[0], p[1] - 1, p[2]))

    def wire(self, p, power):
        self.wires[p] = max(0, power)
        self._support(p)

    def part(self, kind, p, out, value, delay=1):
        self.parts[p] = kind, out, delay, value
        if kind == "torch":
            # A torch without a direction stands on its block.
            self.solid((p[0] - out[0], p[1] - (out == UP), p[2] - out[1]))
        else:
            self._support(p)

    def lane(self, path: str, p, out, value):
        """Lay ">" comparators, "." dust and "#" blocks in a straight line from p."""
        for cell in path:
            if cell == ">":
                self.part("compare", p, out, value)
            elif cell == ".":
                self.wire(p, value)
            else:
                self.solid(p)
            p = p[0] + out[0], p[1], p[2] + out[1]

    def net(self, links, feeds):
        """Dust along the links, with the strengths given at some of its cells."""
        power = dict.fromkeys((p for link in links for p in link), 0) | feeds
        for _ in power:
            for link in links:
                for p, q in pairwise(link):
                    power[p] = max(power[p], power[q] - 1)
                    power[q] = max(power[q], power[p] - 1)
        for p, value in power.items():
            self.wire(p, value)

    def blocks(self):
        solid = self.solids.keys()
        out = dict(self.solids)
        for p, power in self.wires.items():

            def joins(q, d):
                if q not in self.parts:
                    return False
                kind, facing, _, _ = self.parts[q]
                return kind != "repeater" or d in (facing, BACK[facing])

            out[p] = redstone_wire(
                p, power, wires=self.wires, full=solid, opaque=solid, joins=joins
            )
        for p, (kind, d, delay, value) in self.parts.items():
            if kind == "torch" and d == UP:
                out[p] = f"minecraft:redstone_torch[lit={str(bool(value)).lower()}]"
            elif kind == "torch":
                out[p] = wall_torch(FACING[d], lit=bool(value))
            elif kind == "repeater":
                out[p] = repeater(FACING[BACK[d]], delay, powered=bool(value))
            else:
                out[p] = comparator(FACING[BACK[d]], subtract=False, signal=value)
        return out


def _confidence(b: _Builder, maximum: int):
    """Carry the maximum back to the panel and then left to the bar's first lamp."""
    b.wire((TOP, 16, 3), maximum)  # The top of the tower.
    b.lane(">#.#>#.#>#.#>#.", MAXIMUM, NORTH, maximum)
    b.lane(">.", (TOP + 1, 16, PLANE + 2), EAST, maximum)
    # The panel block below the first lamp lights it and hands the signal on.
    b.part("compare", (LEFT, 16, PLANE + 1), NORTH, maximum)
    b.wire((LEFT, 16, PLANE - 1), maximum)
    b.part("compare", (LEFT, 16, PLANE - 2), NORTH, maximum)
    # A powered block with dust on top lifts the signal to the bar.
    b.solid((LEFT, 16, PLANE - 3))
    b.net(
        [[(LEFT, 17, PLANE - 3), (LEFT - 1, 17, PLANE - 3)]],
        {(LEFT, 17, PLANE - 3): maximum},
    )
    b.part("compare", (LEFT - 1, 17, PLANE - 2), SOUTH, max(0, maximum - 1))
    for k in range(15):
        lit = maximum > k
        b.solid((LEFT - k, BAR, PLANE), f"{LAMP}[lit={str(lit).lower()}]")
        if k:
            b.wire((LEFT - k, BAR + 1, PLANE - 1), maximum - k)


def _index(b: _Builder, index: int):
    """Carry the index beside the walls to the decoder."""
    # The tower's last ladder wire becomes a block, which lifts the signal once.
    b.solid((4, 15, 6))
    b.wire((4, 16, 6), index)
    b.solid((5, 16, 6))
    b.lane(">#.#>#", INDEX, NORTH, index)
    # The dust below the last block takes the signal down to the lane.
    b.lane(".#", (5, 15, 0), WEST, index)
    b.lane(">#.#>#.#>#.#>#.#>#", (LANE, 15, -1), NORTH, index)
    b.solid((LANE, 16, PLANE - 1))  # Cuts the lane off from the maximum.
    b.lane(".>#", (LANE, 16, ZERO), NORTH, index)
    b.wire((LANE, 17, NODE), index)
    b.lane(">#", (LANE - 1, FLOOR, NODE), WEST, index)


def _digit_zero(b: _Builder, index: int, maximum: int):
    """Its column is on unless the index or an empty screen turns it off."""
    b.part("repeater", (LANE - 1, FLOOR - 1, ZERO), WEST, index > 0, 4)
    # A torch below the maximum's last dust is lit while nothing scored. Its signal
    # passes under the panel in step with the index.
    blank = maximum == 0
    b.part("torch", (TOP, 15, PLANE + 1), NORTH, blank)
    for z, delay in ((PLANE, 3), (PLANE - 1, 3), (PLANE - 2, 2)):
        b.part("repeater", (TOP, 15, z), NORTH, blank, delay)
    way = [(TOP, 16, ZERO + 1), *_walk((LINE, 16, ZERO + 1), "n w+")]
    b.net([way], {way[0]: 15 * blank, way[2]: 15 * (index > 0)})
    b.solid((COLUMN, FLOOR, ZERO))
    # These cut both signals off from the bar's dust.
    b.solid((TOP, FLOOR, ZERO + 1))
    b.solid((LANE, FLOOR, ZERO))
    b.part("torch", (COLUMN, FLOOR + 1, ZERO), UP, index == 0 and not blank)


def _decoder(b: _Builder, index: int, maximum: int):
    """The two lines, and the columns of torches they switch."""
    b.wire((LINE, FLOOR + 1, NODE), index)
    for k in range(1, 16):
        z = NODE - k
        for level, reached, delay in (
            (FLOOR, index - k + 1, 1),
            (FLOOR + 2, index - k, 2),
        ):
            b.wire((LINE, level, z), reached)
            b.part("repeater", (LINE - 1, level, z), WEST, reached > 0, delay)
            b.solid((COLUMN, level, z))
        b.part("torch", (COLUMN, FLOOR + 1, z), UP, index < k)
    _digit_zero(b, index, maximum)
    for k in range(16):
        for step in range(3):
            level = FLOOR + 3 + 2 * step
            lit = not _powered(k, step, on=index == k and maximum > 0)
            b.part("torch", (COLUMN, level, _place(k)), UP, lit)
            b.solid((COLUMN, level + 1, _place(k)))


def _place(k: int) -> int:
    return NODE - k if k else ZERO


def _powered(k: int, step: int, *, on: bool) -> bool:
    """State of a column's block. The column of digit 0 starts the other way round."""
    return on == (step % 2 == (1 if k else 0))


def _walk(p, path):
    moves = {"e": EAST, "w": WEST, "s": SOUTH, "n": NORTH}
    cells = [p]
    for move in path.split():
        dx, dz = moves[move[0]]
        x, y, z = cells[-1]
        cells.append((x + dx, y + {"+": 1, "-": -1}.get(move[1:], 0), z + dz))
    return cells


def _segment(b: _Builder, s: Segment, name: str, digit: int | None):
    used = [k for k in SEGMENTS if name in SEGMENTS[k]]
    on = digit in used
    x, y = COLUMN + 2 * s.side, FLOOR + 2 + 2 * s.step
    for k in used:
        # Wall torches turn on at a dark block, repeaters at a powered one.
        kind = "repeater" if _powered(k, s.step, on=True) else "torch"
        b.part(kind, (COLUMN + s.side, y, _place(k)), (s.side, 0), digit == k)
    # A repeater refreshes the collector between digit 1 and digit 0.
    back = [(x, y, z) for z in range(NODE - max(used), NODE)]
    b.net([back], {(x, y, _place(digit)): 15} if on and digit else {})
    b.part("repeater", (x, y, NODE), SOUTH, on and digit)
    front = [(x, y, NODE + 1), *_walk((x, y, ZERO), s.path)]
    end = front[-1]
    level = max(y for _, y in s.drivers)
    row = sorted({(CENTER + x, level, PLANE - 2) for x, _ in s.drivers} | {end})
    b.net([front, row], {front[1 if digit == 0 else 0]: 15 * on})
    if level < BASE + 4 and len(s.drivers) == 2:
        # Cuts the lower uprights' dust off from the middle segment's.
        inner = min(s.drivers, key=lambda driver: abs(driver[0]))[0]
        b.solid((CENTER + inner, level + 1, PLANE - 2))
    for across, y in s.drivers:
        b.part("repeater", (CENTER + across, y, PLANE - 1), SOUTH, on, 4 - s.step)
    # A driven lamp also lights the lamps next to it.
    for across, y in s.lamps:
        b.solid((CENTER + across, y, PLANE), f"{LAMP}[lit={str(on).lower()}]")


def _frame(b: _Builder):
    for k in range(15):
        for y in range(BAR - 1, BASE + 12):
            b.solid((LEFT - k, y, PLANE), BLACK)


def build_display(
    index: int, maximum: int, *, mirrored: bool = False
) -> dict[Position, str]:
    """Build the display in its settled state.

    ``mirrored`` is for machines whose placement includes a reflection.
    """
    b = _Builder()
    _confidence(b, maximum)
    _index(b, index)
    _decoder(b, index, maximum)
    for place, name in segment_names(mirrored=mirrored).items():
        _segment(b, WIRES[place], name, index if maximum else None)
    _frame(b)
    return b.blocks()


def add_display(tower: ArgmaxTower, *, mirrored: bool = False) -> ArgmaxTower:
    """Let the display take over both results of a tower."""
    index, maximum = (
        output_strength(tower.blocks[p]) for p in (tower.index, tower.maximum)
    )
    blocks = {p: s for p, s in tower.blocks.items() if p not in REPLACED}
    for p, state in build_display(index, maximum, mirrored=mirrored).items():
        # Both may ask for a support in the same place.
        if state == MAGENTA and blocks.get(p, "").endswith("_concrete"):
            continue
        if blocks.setdefault(p, state) != state:
            raise ValueError((p, blocks[p], state))
    return ArgmaxTower(blocks, INDEX, MAXIMUM, maximum_rt=MAXIMUM_RT)
