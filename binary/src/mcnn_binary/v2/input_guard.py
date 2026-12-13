"""Controlled zero-tick sampling for the folded binary network.

Cells and clock source come from the tested user template. A repeater bus
adds 2 GT per neuron and a fixed six-repeater (12 GT) turnaround. Powered
data blocks suppress the sampling event (zero); unpowered blocks allow it
(one). Every comparator socket faces north, on both banks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mcschematic

from ..hardware import Position, write_manifest, write_schematic
from .folded import input_launch_phases

WHITE = "minecraft:white_concrete"


@dataclass(frozen=True)
class GuardPort:
    data: Position
    output: Position
    clock_tap_gt: int

    @property
    def input_block(self) -> Position:
        x, y, z = self.data
        return x, y, z + 1


@dataclass(frozen=True)
class InputGuard:
    blocks: dict[Position, str]
    clock: Position
    run_switch: Position
    ports: tuple[GuardPort, ...]
    turnaround: tuple[Position, ...]

    def manifest(self):
        width = len(self.ports)
        return {
            "design": "controlled_zero_tick",
            "clock_output": self.clock,
            "run_switch": self.run_switch,
            "run_switch_powered_means": "running",
            "clock_period_gt": 5,
            "clock_frequency_hz_at_20tps": 4,
            "sampling": "One same-GT rail off/on event per frame; data power suppresses it for logical zero",
            "input_encoding": {"data_block_powered": 0, "data_block_unpowered": 1},
            "rail_column_to_neuron": tuple(i ^ 1 for i in range(width)),
            "data_comparator_facing": "north",
            "clock_bus_stage_delay_gt": 2,
            "turnaround_repeaters": self.turnaround,
            "turnaround_delay_gt": 12,
            "turnaround_reference": {
                "outbound_block": (width - 1, -10, 3),
                "returning_block": (width - 2, -10, 4),
                "repeater_arrivals_gt": (2, 4, 6, 8, 10, 12),
            },
            "stopped_state": "Clock bus stays high and forces logical zero after the stop propagates",
            "live_validation": {
                "report": "binary/artifacts/v2/input_guard/validation.json",
                "scope": "See report for tested widths, screens, restart and sustained-input cases",
            },
            "ports": [
                {
                    "data": p.data,
                    "input_block": p.input_block,
                    "output": p.output,
                    "clock_tap_gt": p.clock_tap_gt,
                }
                for p in self.ports
            ],
        }


@lru_cache(maxsize=1)
def _template():
    source = mcschematic.MCSchematic(
        str(Path(__file__).with_name("templates") / "input_guard.schem")
    )
    return {
        # Lit polarity is immaterial to clock observers: they detect both edges.
        # Retain powered=true on bulbs already held high by the stopped bus.
        p: source.getBlockDataAt(p).replace("lit=true", "lit=false")
        if "copper_bulb" in source.getBlockDataAt(p) else source.getBlockDataAt(p)
        for p in source.getStructure().getBlockStates()
        if source.getBlockDataAt(p) != "minecraft:air"
    }


def _aligned(pos):
    x, y, z = pos
    return x - 6, y - 4, z + 3


@lru_cache(maxsize=1)
def _cell():
    return {
        (x - 10, y - 4, z + 3): state
        for (x, y, z), state in _template().items()
        if x in (10, 11)
    }


def build_input_guard(width: int) -> InputGuard:
    if type(width) is not int or width < 4 or width % 4:
        raise ValueError("input guard width must be a positive multiple of four")
    blocks = {}

    def place(pos, state):
        if blocks.setdefault(pos, state) != state:
            raise ValueError(f"input guard blocks overlap at {pos}")

    # The source and its first bus stages are independent of the layer width.
    for pos, state in _template().items():
        if pos[0] <= 5:
            place(_aligned(pos), state)
    for start in range(0, width, 2):
        for (x, y, z), state in _cell().items():
            place((start + x, y, z), state)

    # Three unused stages beyond the last output and three returning stages
    # produce the fixed 12-GT turn. Every active column advances by 2 GT.
    end = width + 11
    for x in range(4, end):
        if x % 2 == 0:
            place(_aligned((x, -7, 0)), WHITE)
            place(
                _aligned((x, -6, 0)),
                "minecraft:repeater[delay=1,facing=west,locked=false,powered=true]",
            )
        else:
            place(_aligned((x, -6, 0)), WHITE)
    place(_aligned((end, -6, 0)), WHITE)
    for x in range(5, end):
        if x % 2:
            place(_aligned((x, -7, 1)), WHITE)
            place(
                _aligned((x, -6, 1)),
                "minecraft:repeater[delay=1,facing=east,locked=false,powered=true]",
            )
        else:
            place(_aligned((x, -6, 1)), WHITE)
    place(_aligned((end, -7, 1)), WHITE)
    place(
        _aligned((end, -6, 1)),
        "minecraft:redstone_wire[east=side,north=side,power=15,south=side,west=side]",
    )

    # Power the existing block beneath the front ascending rail on BOTH banks.
    # Keeping all sockets north-facing preserves screen geometry and ordering.
    for x in range(width):
        place((x, -11, 0), WHITE)
    run_switch = (-6, -9, 6)
    place(run_switch, "minecraft:lever[face=wall,facing=west,powered=false]")
    phases = input_launch_phases(width)
    ports = tuple(
        GuardPort((i ^ 1, -10, 0), (i, 0, 2 if i % 2 == 0 else 4), 4 + 2 * phase)
        for i, phase in enumerate(phases)
    )
    turn = tuple(
        (x, -10, z)
        for x, z in (
            (width, 3),
            (width + 2, 3),
            (width + 4, 3),
            (width + 3, 4),
            (width + 1, 4),
            (width - 1, 4),
        )
    )
    return InputGuard(blocks, (-3, -10, 3), run_switch, ports, turn)


def export_input_guard(width: int, output: str | Path) -> tuple[Path, Path]:
    guard = build_input_guard(width)
    schematic = mcschematic.MCSchematic()
    for pos, state in guard.blocks.items():
        schematic.setBlock(pos, state)
    path = write_schematic(schematic, output)
    return path, write_manifest(path, guard.manifest())
