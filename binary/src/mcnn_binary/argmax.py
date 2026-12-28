"""Winding argmax tower for up to 16 analog outputs.

The outputs settle one redstone tick after each other, from the bottom row up.
The tower climbs at the same speed, so every frame reaches the top as one wave.
Per row it does three things:

* A comparator lifts the running maximum by one level. The row's score joins it
  in the dust on the next block.
* A subtracting comparator tests score > maximum - 1. It fires exactly when the
  row equals the new maximum.
* That pulse writes 15 into an index ladder which loses one level per row.

At the top the ladder reads 15 minus the distance to the last row that fired:
the argmax itself. Equal scores select the higher row. With fewer than 16 rows
the ladder and the maximum continue to the same height, so index r always reads
r. The index and the maximum leave at the front in the same tick. A maximum of
zero separates "every score is zero" from class 0.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mcnn_binary.hardware import comparator, redstone_wire, repeater
from mcnn_binary.v2.folded import LIME

ROWS = 16
LATENCY_RT = 5
"""From the last row's output comparator to both result comparators (16 rows)."""

PURPLE = "minecraft:purple_concrete"
GLASS = "minecraft:purple_stained_glass"
COLORS = {"w": LIME, "o": GLASS}

# Four levels, seen from above, repeat up the tower from the bottom row. The
# first column faces the output comparators, which point down the page into the
# first cell. On the last level the front of the ladder is free for the index
# comparator.
#   x score   m maximum   q maximum - 1   d update test   r repeater (R: 2 RT)
#   u update  a, b, i index ladder        # support       o glass support
#   w block of the output wall which an output comparator writes to
# Arrows give a component's output direction and * marks dust. Glass is
# used only where a solid block would cut a wire or join two signals.
TILE = (
    """
    w  *x .  .  .  .
    .  #  >x x  >d u
    #  .  #  *m *q vR
    .  #  vm .  #  *a
    .  .  m  .  #  ^i
    .  #  #  .  o  *b
    .  .  #  #  .  .
    """,
    """
    vx #  .  #  #  .
    x  .  m  #  .  #
    *x #  ^m .  #  .
    .  vx #  .  *b o
    .  x  *m .  vi #
    .  vd *q .  *a #
    .  u  >r >r u  .
    """,
    """
    w  >x x  >d >r u
    .  #  *m *q .  vr
    #  vm #  .  .  u
    .  m  .  .  #  *a
    #  #  .  .  #  ^i
    .  #  .  #  o  *b
    .  .  .  .  .  .
    """,
    """
    vx #  .  .  .  .
    x  .  #  .  #  .
    vx #  >m m  #  #
    x  *m #  .  *b o
    vd *q .  .  vi #
    u  >r u  >r *a #
    .  .  .  .  .  .
    """,
)
ARROWS = {">": (1, 0), "<": (-1, 0), "v": (0, 1), "^": (0, -1)}
SIDES = tuple(ARROWS.values())
LADDER = ("*a", "*b", "i")

Cell = tuple[int, int, int]


def _parse(tile):
    return tuple(
        {
            (x, z): cell
            for z, line in enumerate(level.split("\n")[1:-1], start=1)
            for x, cell in enumerate(line.split())
            if cell != "."
        }
        for level in tile
    )


CELLS = _parse(TILE)
INDEX = (4, ROWS - 1, 7)
MAXIMUM = (3, ROWS + 1, 7)
# The maximum climbs one more step straight above the tower. Three comparators
# give it the index's delay, and it ends two levels higher, so wires on the two
# outputs never connect.
TOP = {
    INDEX: "vi",
    (4, ROWS - 2, 7): "#",
    (3, ROWS, 3): "*m",
    (3, ROWS, 4): "vm",
    (3, ROWS - 1, 4): "#",
    (3, ROWS, 5): "m",
    (3, ROWS + 1, 5): "*m",
    (3, ROWS + 1, 6): "vm",
    (3, ROWS, 6): "#",
    MAXIMUM: "vm",
    (3, ROWS, 7): "#",
}


def level_cells(y: int) -> dict[tuple[int, int], str]:
    return CELLS[y % 4]


def _is_part(cell: str) -> bool:
    return cell[0] in ARROWS or cell[0] == "*"


@dataclass(frozen=True)
class ArgmaxTower:
    """Blocks in tower coordinates (across, level, away from the outputs)."""

    blocks: dict[Cell, str]
    index: Cell
    maximum: Cell
    index_rt: int = LATENCY_RT
    maximum_rt: int = LATENCY_RT


def tower_cells(rows: int) -> dict[Cell, str]:
    """Stack the tile and keep only the solids which support or carry something."""
    if not 1 <= rows <= ROWS:
        raise ValueError("The argmax tower supports 1 to 16 outputs")

    def tile(x, y, z):
        return level_cells(y).get((x, z))

    cells = {}
    for y in range(ROWS):
        for (x, z), cell in level_cells(y).items():
            if not _is_part(cell):
                continue
            ladder = cell[:2] in LADDER or cell[1] in LADDER
            above = ladder or cell[1] == "m"
            if (y >= rows and not above) or (y == 0 and ladder and cell != "*a"):
                continue
            cells[x, y, z] = cell
    cells.update({(0, y, 1): tile(0, y, 1) for y in range(0, rows, 2)})
    for (x, y, z), cell in list(cells.items()):
        if not _is_part(cell):
            continue
        needed = [(x, y - 1, z)]
        if cell[0] in ARROWS:
            dx, dz = ARROWS[cell[0]]
            needed += [(x + dx, y, z + dz), (x - dx, y, z - dz)]
        elif tile(x, y + 1, z) == "#" and any(
            cells.get((x + dx, y + 1, z + dz), "").startswith("*") for dx, dz in SIDES
        ):
            # An opaque block keeps this dust from climbing to its neighbor.
            needed.append((x, y + 1, z))
        for p in needed:
            solid = tile(*p)
            if solid and not _is_part(solid):
                # The ladder starts on the bottom row, so no glass is needed there.
                cells[p] = "#" if solid == "o" and p[1] < 1 else solid
    cells |= TOP
    # The wall already contains the odd rows' output comparators.
    return {p: c for p, c in cells.items() if (p[0], p[2], c) != (0, 1, "vx")}


def build_argmax(scores: Sequence[int]) -> ArgmaxTower:
    """Build the tower in the settled state for the initial output strengths."""
    rows = len(scores)
    cells = tower_cells(rows)
    maximum = index = 0
    level = []
    for y in range(ROWS):
        score = scores[y] if y < rows else 0
        maximum = max(maximum, score)
        fires = y < rows and score == maximum > 0
        carried = max(0, index - 1)
        index = 15 if fires else carried
        level.append(
            {
                "x": score,
                "m": maximum,
                "q": max(0, maximum - 1),
                "d": int(fires),
                "r": fires,
                "R": fires,
                "i": carried,
                "b": carried,
                "a": index,
            }
        )
    # Local axes: across = east, away from the outputs = south.
    facing = {(1, 0): "west", (-1, 0): "east", (0, 1): "north", (0, -1): "south"}
    wires = {p for p, cell in cells.items() if cell[0] == "*"}
    full = {p for p, cell in cells.items() if not _is_part(cell)}
    opaque = {p for p in full if cells[p] != "o"}

    def joins(q, d):
        cell = cells.get(q, ".")
        return cell[0] in ARROWS and (
            cell[1] not in "rR" or ARROWS[cell[0]] in (d, (-d[0], -d[1]))
        )

    blocks = {}
    for p, cell in cells.items():
        if not _is_part(cell):
            blocks[p] = COLORS.get(cell, PURPLE)
            continue
        kind = cell[1]
        value = index if p == INDEX else level[min(p[1], ROWS - 1)][kind]
        if cell[0] == "*":
            blocks[p] = redstone_wire(
                p, value, wires=wires, full=full, opaque=opaque, joins=joins
            )
        elif kind in "rR":
            blocks[p] = repeater(
                facing[ARROWS[cell[0]]], 1 + (kind == "R"), powered=value
            )
        else:
            blocks[p] = comparator(
                facing[ARROWS[cell[0]]], subtract=kind == "d", signal=value
            )
    return ArgmaxTower(blocks, INDEX, MAXIMUM)
