"""Fold a binary layer around one solid bookshelf weight wall."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mcschematic
from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL, bookshelf_block

from ..hardware import (
    GRAY,
    GREEN,
    LIGHT_BLUE,
    Position,
    comparator,
    repeater,
    wall_torch,
)

MAX = MAX_BOOKSHELF_SIGNAL
YELLOW = "minecraft:yellow_concrete"
ORANGE = "minecraft:orange_concrete"
LIME = "minecraft:lime_concrete"
SUPPORT_COLORS = (GRAY, YELLOW, ORANGE, LIME)
FIRST_SOURCE_SHELF: Position = (-1, 0, 0)
PASTE_ORIGIN: Position = (
    FIRST_SOURCE_SHELF[0], FIRST_SOURCE_SHELF[1] - 2, FIRST_SOURCE_SHELF[2]
)


@dataclass(frozen=True)
class FoldedLayer:
    schematic: mcschematic.MCSchematic
    inputs: tuple[Position, ...]
    outputs: tuple[Position, ...]
    threshold_taps: tuple[tuple[Position, ...], ...] = ()
    parameter_shelves: tuple[Position, ...] = ()


def input_launch_phases(width: int) -> list[int]:
    """Launch outbound inputs left to right, then return inputs after the turn."""
    return [i // 2 if i % 2 == 0 else width + 4 - i // 2 for i in range(width)]


def weight_slope(output: int, inputs: int) -> tuple[int, ...]:
    """Shelf encoding is 15 - slope * weight in physical connection order."""
    return tuple(1 if (output + column) % 2 == 0 else -1 for column in range(inputs))


def rail_bias_interval(idle_difference, max_outbound_cost):
    """Convert rail costs to bias bounds for scalars or batches of rows."""
    return idle_difference - MAX, idle_difference + MAX - max_outbound_cost - 1


def row_bias_limits(strengths: Sequence[int], output: int) -> tuple[int, int]:
    """Bias interval that keeps both source strengths in range and the outbound rail live."""
    idle = [15] * len(strengths) if output % 2 else strengths
    difference = sum(idle[::2]) - sum(idle[1::2])
    max_cost = sum(max(15, strength) for strength in strengths[::2])
    if max_cost >= MAX:
        raise ValueError(f"row {output}: accumulator would clip on the outbound rail")
    return rail_bias_interval(difference, max_cost)


def _plan(row: Sequence[int], bias: int, y: int) -> tuple[list[int], int, int]:
    """Calibrate the turn and source so the return rail yields max(0, score)."""
    strengths = [15 - slope * w for w, slope in zip(row, weight_slope(y, len(row)), strict=True)]
    if any(not 0 <= strength <= MAX for strength in strengths):
        raise ValueError(f"row {y}: weight exceeds its polarity range")
    low, high = row_bias_limits(strengths, y)
    if not low <= bias <= high:
        raise ValueError(f"row {y}: bias exceeds folded rail capacity [{low}, {high}]")
    delta = low + MAX - bias
    turn = MAX - max(0, delta)
    source = turn + delta
    return strengths, source, turn


def build_folded_layer(
    weights: Sequence[Sequence[int]],
    biases: Sequence[int],
    *,
    observer_taps: bool = False,
    threshold_gaps: Sequence[Sequence[int]] | None = None,
) -> FoldedLayer:
    """Use even width and one shelf at every (column, row, 3)."""
    if not weights or len(weights) != len(biases):
        raise ValueError("need matching, nonempty weights and biases")
    width = len(weights[0])
    if width < 2 or width % 2 or any(len(row) != width for row in weights):
        raise ValueError("fold requires a common even input width of at least two")
    if any(type(v) is not int for row in weights for v in row) or any(
        type(v) is not int for v in biases
    ):
        raise ValueError("weights and biases must be integers")

    if threshold_gaps is not None:
        if (
            observer_taps
            or len(threshold_gaps) != len(weights)
            or any(len(row) != 14 for row in threshold_gaps)
        ):
            raise ValueError("hex outputs require 14 threshold gaps per final output")
        if any(type(gap) is not int or not 0 <= gap <= MAX
               for row in threshold_gaps for gap in row):
            raise ValueError("threshold gaps must be nonnegative integer shelf strengths")

    blocks: dict[Position, str] = {}
    inputs: list[Position] = []
    outputs: list[Position] = []
    threshold_taps: list[tuple[Position, ...]] = []
    parameter_shelves: list[Position] = []

    def place(pos: Position, block: str) -> None:
        old = blocks.setdefault(pos, block)
        if old != block:
            if old in SUPPORT_COLORS and block in SUPPORT_COLORS:
                blocks[pos] = max((old, block), key=SUPPORT_COLORS.index)
                return
            raise ValueError(f"folded modules overlap at {pos}: {old} / {block}")

    def gate(pos: Position, facing: str, signal: int, *, subtract: bool = False, support: str = GRAY):
        x, y, z = pos
        if not blocks.get((x, y - 1, z), "").startswith("minecraft:chiseled_bookshelf"):
            place((x, y - 1, z), support)
        place(pos, comparator(facing, subtract=subtract, signal=signal))

    def shelf(pos: Position, strength: int, facing: str, *, parameter: bool = True):
        place(pos, bookshelf_block(strength).replace("facing=north", f"facing={facing}"))
        if parameter:
            parameter_shelves.append(pos)

    for y, (row, bias) in enumerate(zip(weights, biases, strict=True)):
        strengths, acc, turn_strength = _plan(row, bias, y)
        parity = y % 2
        idle = [15 if parity else v for v in strengths]
        turn = width + (1 if parity == 0 else 0)
        source_x, source_y, source_z = FIRST_SOURCE_SHELF
        shelf((source_x + parity, source_y + y, source_z), acc, "south")
        for x in range(parity, turn, 2):
            used = x < width
            if used:
                i = x ^ parity
                acc -= idle[i]
                gate((x, y, 1), "south", idle[i])
                shelf((x, y, 3), strengths[i], "south")
            gate((x, y, 0), "west", acc, subtract=used)
            place((x + 1, y, 0), GRAY)

        # The odd rows have one fewer outbound comparator before the bend.
        # Add that tick here so both rows share the same input phase schedule.
        turn_stages = (1, 2, 4, 5) if parity else (1, 3, 5)
        for z in turn_stages:
            gate((turn, y, z), "north", acc, support=YELLOW)
        for z in (2, 3, 4):
            if z not in turn_stages:
                place((turn, y, z), YELLOW)
        shelf((turn + 1, y, 6), turn_strength, "south")
        acc = max(0, turn_strength - acc)
        gate((turn, y, 6), "east", acc, subtract=True, support=YELLOW)

        for x in range(turn - 2, -1, -2):
            used = x < width
            if used:
                i = x ^ parity
                acc = max(0, acc - idle[i])
                gate((x, y, 5), "north", idle[i])
                shelf((x, y, 3), strengths[i], "north")
            place((x + 1, y, 6), YELLOW if x + 1 == turn - 1 else GRAY)
            gate((x, y, 6), "east", acc, subtract=used)

        if threshold_gaps is not None:
            # Both rows share the same activation column, staggered along z.
            x = -4
            straight_bend = parity == 0
            bend_x = x if straight_bend else x + 1
            for relay_x in range(-1 - parity, bend_x, -2):
                place((relay_x + 1, y, 6), ORANGE)
                gate((relay_x, y, 6), "east", acc, support=ORANGE)
            place((bend_x, y, 6), ORANGE)
            z = 5 if straight_bend else 4
            if straight_bend:
                gate((x, y, z), "south", acc, support=ORANGE)
            else:
                # Invert twice to step into the shared column without
                # occupying the neighboring row's straight-through bend.
                gate((x + 1, y, 5), "south", acc, support=ORANGE)
                shelf((x + 2, y, z), MAX, "east", parameter=False)
                gate((x + 1, y, z), "east", MAX - acc, subtract=True, support=ORANGE)
                shelf((x, y, 5), MAX, "west", parameter=False)
                gate((x, y, z), "south", acc, subtract=True, support=ORANGE)
            taps = [(x, y, z)]
            residuals = [acc]
            for gap in threshold_gaps[y]:
                place((x, y, z - 1), LIME)
                z -= 2
                shelf((x + 2, y, z), gap, "east")
                gate((x + 1, y, z), "east", gap, support=LIME)
                acc = max(0, acc - gap)
                gate((x, y, z), "south", acc, subtract=True, support=LIME)
                taps.append((x, y, z))
                residuals.append(acc)

            # Each surviving stage injects strength 15. After the last
            # injection, each remaining stage subtracts one from the signal.
            decoder_x = x - 2
            strength = 0
            for index, ((_, _, tap_z), residual) in enumerate(zip(taps, residuals, strict=True)):
                injection_z = tap_z - 1
                place((x, y, injection_z), LIME)
                place((x - 1, y - 1, injection_z), LIME)
                place((x - 1, y, injection_z), repeater("east", powered=residual > 0))
                place((decoder_x, y, injection_z), LIME)
                if residual:
                    strength = 15
                last = index == len(taps) - 1
                read_z = tap_z - 2
                if not last:
                    pos = (decoder_x - 2, y, read_z)
                    shelf(pos, 1, "west", parameter=False)
                    gate((decoder_x - 1, y, read_z), "west", 1, support=LIME)
                    strength = max(0, strength - 1)
                gate((decoder_x, y, read_z), "south", strength,
                     subtract=not last, support=LIME)
            output = (decoder_x, y, read_z)
            threshold_taps.append(tuple(taps))
        elif observer_taps:
            output = (1 - parity, y, 6)
            if not parity:
                place((0, y, 6), GRAY)
        else:
            if parity == 0:
                place((0, y, 6), GRAY)
                output = (0, y, 7)
                facing = "north"
            else:
                output = (-1, y, 6)
                facing = "east"
            x, _, z = output
            place((x, y - 1, z), GREEN)
            place(output, repeater(facing, powered=acc > 0))
        outputs.append(output)

    for i in range(width):
        z = 2 if i % 2 == 0 else 4
        for y in range(-2, len(weights)):
            x = i ^ (y % 2)
            place((x, y, z), LIGHT_BLUE)
            if y < len(weights) - 1:
                next_x = x ^ 1
                facing = "west" if next_x < x else "east"
                place((next_x, y, z), wall_torch(facing, lit=y % 2 == 0))
        # Feed the first support from the outside, at the bottom of the tower.
        lever_z = z - 1 if i % 2 == 0 else z + 1
        inputs.append((i, -2, lever_z))
        face = "north" if i % 2 == 0 else "south"
        place(inputs[-1], f"minecraft:lever[face=wall,facing={face},powered=false]")

    schematic = mcschematic.MCSchematic()
    for pos, block in blocks.items():
        schematic.setBlock(pos, block)
    return FoldedLayer(
        schematic, tuple(inputs), tuple(outputs), tuple(threshold_taps),
        tuple(parameter_shelves),
    )
