"""Compact clocked input register beneath the first folded layer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import mcschematic

from ..hardware import GRAY, LIGHT_BLUE, Position, comparator, repeater, wall_torch, write_manifest, write_schematic
from .folded import YELLOW, input_launch_phases

CYAN = "minecraft:cyan_concrete"
GLASS = "minecraft:cyan_stained_glass"


@dataclass(frozen=True)
class GuardPort:
    data: Position
    output: Position
    launch_rt: int


@dataclass(frozen=True)
class InputGuard:
    blocks: dict[Position, str]
    clock: Position
    run_switch: Position
    ports: tuple[GuardPort, ...]

    def manifest(self):
        return {
            "clock_output": self.clock,
            "run_switch": self.run_switch,
            "run_switch_powered_means": "paused",
            "clock_period_rt": 4,
            "clock_idle_strength": 15,
            "clock_low_rt": 2,
            "clock_initialization_rt": len(self.ports) + 8,
            "minimum_launch_interval_rt": 4,
            "ports": [
                {"data": p.data, "output": p.output, "launch_rt": p.launch_rt}
                for p in self.ports
            ],
        }


def dust(*, north="none", south="none", east="side", west="side", power=0):
    return (
        f"minecraft:redstone_wire[east={east},north={north},power={power},"
        f"south={south},west={west}]"
    )


_MIRROR_WORDS = {"north": "south", "south": "north", "east": "west", "west": "east"}


def _return_block(block: str) -> str:
    # Mirror facing values and dust connection names together.
    return re.sub(r"north|south|east|west", lambda match: _MIRROR_WORDS[match[0]], block)


def build_input_guard(width: int) -> InputGuard:
    if type(width) is not int or width <= 0 or width % 4:
        raise ValueError("input guard width must be a positive multiple of four")

    blocks: dict[Position, str] = {}
    turn = width + 4

    def place(pos: Position, state: str):
        x, y, z = pos
        pos = (x - 3, y - 6, z)
        if blocks.setdefault(pos, state) != state:
            raise ValueError(f"input guard blocks overlap at {pos}")

    def bank(pos: Position, state: str, returning: bool):
        x, y, z = pos
        if returning:
            pos = (turn - x, y, 5 - z)
            state = _return_block(state)
        place(pos, state)

    cell = {
        (0, 3, 0): dust(north="none", south="side", west="none", power=14),
        (1, 3, 0): repeater("west", 2, powered=True),
        (2, 3, 0): comparator("west", subtract=False, signal=15),
        (3, 3, 0): repeater("north", 2).replace("locked=false", "locked=true"),
        (2, 1, 0): dust(south="up", west="none", power=14),
        (3, 1, 0): dust(power=13),
        (4, 1, 0): comparator("west", subtract=False, signal=13),
        (5, 1, 0): repeater("north", 2).replace("locked=false", "locked=true"),
        (3, 3, 1): CYAN,
        (3, 4, 1): "minecraft:redstone_torch[lit=true]",
        (5, 1, 2): wall_torch("south"),
        (5, 2, 2): CYAN,
        (5, 3, 2): "minecraft:redstone_torch[lit=false]",
        (5, 4, 2): CYAN,
        (5, 4, 1): wall_torch("north"),
    }
    for dx in range(4):
        cell[dx, 2, 0] = GLASS if dx == 2 else CYAN
        cell[dx + 2, 0, 0] = CYAN

    for returning in (False, True):
        for x in range(width + 2):
            if x % 2:
                state = repeater("west", powered=True)
            else:
                north = ("up" if x % 4 == 0 else "side") if x < width else "none"
                state = dust(north=north, south="side" if x == 0 else "none",
                             west="none" if x == 0 else "side", power=15)
            bank((x, 2, 1), state, returning)
            bank((x, 1, 1), CYAN, returning)

        for x in range(0, width, 4):
            for (dx, y, z), state in cell.items():
                bank((x + dx, y, z), state, returning)
            for dx in (3, 5):
                column = x + dx
                if returning:
                    column = turn - column
                    place((column, 5, 4), LIGHT_BLUE)
                    place((column + 1, 5, 4), wall_torch("east", lit=False))
                    place((column + 1, 6, 4), LIGHT_BLUE)
                else:
                    place((column, 5, 1), GRAY)
                    place((column, 5, 2), wall_torch("south", lit=False))
                    place((column + 1, 5, 2), LIGHT_BLUE)
                    place((column, 6, 2), LIGHT_BLUE)

    # The outbound tail has one extra repeater before the two-tick turn.
    # This gives width/2 + 5 ticks between the heads of the two banks.
    for x in (turn - 2, turn - 1):
        place((x, 2, 1), repeater("west", powered=True))
        place((x, 1, 1), CYAN if x == turn - 2 else YELLOW)
    place((turn, 2, 1), YELLOW)
    for z in (2, 3):
        place((turn, 1, z), YELLOW)
        place((turn, 2, z), repeater("north", powered=True))
    place((0, 1, 2), CYAN)
    place((0, 2, 2), repeater("south", powered=True))

    # One tick each in the feedback repeater and subtract comparator.
    # The lever drives the output wire high, also asserting feedback, so
    # the paused waveform stays high and the input samplers remain locked.
    clock = (0, 2, 3)
    for dx, z, state in (
        (0, 3, dust(north="side", south="side", west="none", east="none", power=14)),
        (0, 4, dust(north="side", south="side", power=15)),
        (0, 5, dust(north="side", south="side", west="none", east="none", power=14)),
        (0, 6, comparator("south", signal=0)),
        (0, 7, "minecraft:redstone_block"),
        (1, 4, dust(north="none", south="side", east="none", power=14)),
        (1, 5, repeater("north", powered=True)),
        (1, 6, dust(north="side", west="side", east="none", power=15)),
    ):
        place((dx, 1, z), CYAN)
        place((dx, 2, z), state)
    place((-1, 1, 4), CYAN)
    place((-1, 2, 4), "minecraft:lever[face=floor,facing=south,powered=true]")

    ports = []
    for i, phase in enumerate(input_launch_phases(width)):
        returning = i % 2
        rank = (width - 1 - i) // 2 if returning else i // 2
        y = -3 if rank % 2 == 0 else -5
        x = i - 1 if returning else i
        data = (x, y, 6 if returning else -1)
        output = (i, 0, 4 if returning else 2)
        ports.append(GuardPort(data, output, 8 + phase))
    return InputGuard(blocks, (clock[0] - 3, clock[1] - 6, clock[2]), (-4, -4, 4), tuple(ports))


def export_input_guard(width: int, output: str | Path) -> tuple[Path, Path]:
    guard = build_input_guard(width)
    schematic = mcschematic.MCSchematic()
    for pos, state in guard.blocks.items():
        schematic.setBlock(pos, state)
    path = write_schematic(schematic, output)
    return path, write_manifest(path, guard.manifest())
