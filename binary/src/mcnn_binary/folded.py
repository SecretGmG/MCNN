"""Export a single folded bookshelf layer with bottom inputs and binary outputs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mcschematic
from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL, bookshelf_block

Position = tuple[int, int, int]
MAX = MAX_BOOKSHELF_SIGNAL
GRAY = "minecraft:light_gray_concrete"
BLUE = "minecraft:light_blue_concrete"
ORANGE = "minecraft:orange_concrete"
DUST = "minecraft:redstone_wire"
INPUT_Y = -6
INPUT_PITCH = 5
PAIR_PITCH = 26


@dataclass(frozen=True)
class FoldedLayer:
    schematic: mcschematic.MCSchematic
    inputs: tuple[Position, ...]
    outputs: tuple[Position, ...]


def _plan(row: Sequence[int], bias: int, even: bool) -> tuple[list[int], int, int]:
    costs = [0, 0]
    strengths = []
    max_outbound_cost = 0
    for i, weight in enumerate(row):
        outbound = i % 2 == (0 if even else 1)
        # The upper towers invert. The final lower return tap inherits that
        # polarity through the end cap.
        inverted = not even or i == len(row) - 1
        slope = 1 if outbound else -1
        if inverted:
            slope = -slope
        strength = 15 - slope * weight
        if not 0 <= strength <= MAX:
            raise ValueError("weight exceeds the bookshelf range for its input polarity")
        strengths.append(strength)
        costs[not outbound] += 15 if inverted else strength
        if outbound:
            max_outbound_cost += max(strength, 15)

    # All operations after the fold subtract nonnegative quantities, so
    # clamping anywhere on that rail gives the same strict-positive result.
    delta = costs[0] - costs[1] - bias
    turn = MAX - max(0, delta)
    source = turn + delta
    if not 0 <= turn <= MAX or not max_outbound_cost < source <= MAX:
        raise ValueError("accumulator would clip on the outbound rail")
    return strengths, source, turn


def build_folded_layer(
    weights: Sequence[Sequence[int]], biases: Sequence[int]
) -> FoldedLayer:
    """Build even-width rows in pairs, with one bottom lever per logical input."""
    if not weights or len(weights) != len(biases):
        raise ValueError("need matching, nonempty weights and biases")
    width = len(weights[0])
    if width < 2 or width % 2 or any(len(row) != width for row in weights):
        raise ValueError("fold requires a common even input width of at least two")
    if any(type(v) is not int for row in weights for v in row) or any(
        type(v) is not int for v in biases
    ):
        raise ValueError("weights and biases must be integers")

    blocks: dict[Position, str] = {}
    outputs = []
    inputs = []
    branches: list[set[int]] = [set() for _ in range(width)]

    def place(pos: Position, block: str) -> None:
        old = blocks.setdefault(pos, block)
        if {old, block} == {GRAY, BLUE}:
            blocks[pos] = BLUE
        elif old != block:
            raise ValueError(f"folded modules overlap at {pos}")

    def gate(pos: Position, facing: str, signal: int, *, subtract: bool = False):
        x, y, z = pos
        mode = "subtract" if subtract else "compare"
        powered = str(signal > 0).lower()
        place((x, y - 1, z), GRAY)
        place(pos, f"minecraft:comparator[facing={facing},mode={mode},powered={powered}]"
              f"{{OutputSignal:{signal}}}")

    def shelf(pos: Position, strength: int, facing: str):
        place(pos, bookshelf_block(strength).replace("facing=north", f"facing={facing}"))

    def repeater(pos: Position, facing: str, support: str, powered: bool = False):
        x, y, z = pos
        place((x, y - 1, z), support)
        place(pos, f"minecraft:repeater[facing={facing},delay=1,locked=false,"
              f"powered={str(powered).lower()}]")

    def tower(pos: Position, index: int, direction: int):
        x, top, z = pos
        place(pos, BLUE)
        facing = "south" if direction == 1 else "north"
        for y in range(INPUT_Y, top):
            base = z - (top - y) * direction
            place((x, y, base), BLUE)
            lit = str((y - INPUT_Y) % 2 == 0).lower()
            place((x, y, base + direction),
                  f"minecraft:redstone_wall_torch[facing={facing},lit={lit}]")
        base = z - (top - INPUT_Y) * direction
        repeater((x + 1, INPUT_Y, base), "east", BLUE)
        branches[index].add(base)

    edge = INPUT_PITCH * (width - 1)
    for first in range(0, len(weights), 2):
        z = PAIR_PITCH * (first // 2)
        for even in (True, False):
            index = first + (0 if even else 1)
            active = index < len(weights)
            row, bias = (weights[index], biases[index]) if active else ([0] * width, 0)
            strengths, acc, turn_strength = _plan(row, bias, even)
            y = 0 if even else 1
            parity = y
            turn = edge + (6 if even else 5)
            shelf((parity - 1, y, z), acc, "south")

            # Fill the wall between staggered weight taps.
            for x in range(edge + 1):
                if x % INPUT_PITCH:
                    shelf((x, y, z + 3), 0, "south")
            for x in range(parity, turn, 2):
                used = x <= edge and x % INPUT_PITCH == 0
                if used:
                    i = x // INPUT_PITCH
                    strength = strengths[i]
                    v = strength if even else 15
                    acc -= v
                    tower((x, y, z + 2), i, 1)
                    gate((x, y, z + 1), "south", v)
                    shelf((x, y, z + 3), strength, "south")
                gate((x, y, z), "west", acc, subtract=used)
                place((x + 1, y, z), GRAY)

            for dz in (1, 3, 5):
                gate((turn, y, z + dz), "north", acc)
                if dz < 5:
                    place((turn, y, z + dz + 1), GRAY)
            shelf((turn + 1, y, z + 6), turn_strength, "south")
            acc = max(0, turn_strength - acc)
            gate((turn, y, z + 6), "east", acc, subtract=True)

            for x in range(turn - 2, -1, -2):
                used = x <= edge and x % INPUT_PITCH == 0
                if used:
                    i = x // INPUT_PITCH
                    wrap = even and x == edge
                    v = 15 if wrap or not even else strengths[i]
                    acc = max(0, acc - v)
                    if wrap:
                        place((x, y, z + 4), BLUE)
                    else:
                        tower((x, y, z + 4), i, -1)
                    gate((x, y, z + 5), "north", v)
                    shelf((x, y, z + 3), strengths[i], "north")
                place((x + 1, y, z + 6), GRAY)
                gate((x, y, z + 6), "east", acc, subtract=used)

            if even:
                place((0, y, z + 6), GRAY)
                output = (0, y, z + 7)
                facing = "north"
            else:
                output = (-1, y, z + 6)
                facing = "east"
            repeater(output, facing, GRAY, acc > 0)
            if active:
                outputs.append(output)

        # The upper final outbound tap feeds the lower return tap around
        # the flush edge. Both taps use the upper tower's inverted signal.
        for dx, dy, dz, facing in (
            (1, 1, 2, "west"), (2, 1, 2, "west"),
            (3, 1, 3, "north"), (1, 0, 4, "east"),
        ):
            repeater((edge + dx, dy, z + dz), facing, ORANGE, True)
        place((edge + 3, 1, z + 2), ORANGE)
        for dx, dy, power in ((3, 1, 15), (2, 0, 14)):
            place((edge + dx, dy - 1, z + 4), ORANGE)
            place((edge + dx, dy, z + 4), f"{DUST}[power={power}]")

    for i, taps in enumerate(branches):
        x = i * INPUT_PITCH + 2
        start = min(taps) - 2
        inputs.append((x, INPUT_Y, start))
        place((x, INPUT_Y - 1, start), BLUE)
        place(inputs[-1], "minecraft:lever[face=floor,facing=north,powered=false]")
        since_repeater = 0
        for z in range(start + 1, max(taps) + 1):
            if since_repeater >= 10 and z not in taps:
                repeater((x, INPUT_Y, z), "north", BLUE)
                since_repeater = 0
            else:
                place((x, INPUT_Y - 1, z), BLUE)
                place((x, INPUT_Y, z), DUST)
                since_repeater += 1

    schematic = mcschematic.MCSchematic()
    for pos, block in blocks.items():
        schematic.setBlock(pos, block)
    return FoldedLayer(schematic, tuple(inputs), tuple(outputs))
