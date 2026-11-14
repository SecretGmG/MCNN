"""Route the two banks of a folded handoff and build their tower receivers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..hardware import GRAY, GREEN, Position, comparator, repeater, wall_torch
from .folded import input_launch_phases

BULB = "minecraft:waxed_copper_bulb[lit=false,powered=false]"
READER = comparator("north", subtract=False, signal=0)
OBSERVER_FACING = {
    (-1, 0, 0): "west", (1, 0, 0): "east",
    (0, -1, 0): "down", (0, 1, 0): "up", (0, 0, -1): "north",
}
TERMINAL_Y = -3


def walk(*corners: Position) -> tuple[Position, ...]:
    """Walk successive axis-aligned segments without repeating their joints."""
    path = [corners[0]]
    for start, end in zip(corners, corners[1:]):
        for axis, (a, b) in enumerate(zip(start, end, strict=True)):
            if a != b:
                step = 1 if a < b else -1
                for value in range(a + step, b + step, step):
                    path.append((*start[:axis], value, *start[axis + 1:]))
    return tuple(path)


@dataclass(frozen=True)
class Lane:
    tap: Position
    column: int
    path: tuple[Position, ...]
    bridge: Position
    crossing: Position

    @property
    def return_bank(self) -> bool:
        return self.column % 2 == 0

    @property
    def receiver_delay(self) -> int:
        # Delay budget in the scheduler's reference plane. Both towers
        # arrive one tick later at the physical probe.
        return 4 if self.return_bank else 2

    @property
    def observer_delay(self) -> int:
        return len(self.path) - 2


def route_lanes(width: int, target: int | None = None) -> list[Lane]:
    if width < 4 or width % 4:
        raise ValueError("the ordered fold requires a positive multiple of four lanes")
    half = width // 2
    result = []
    for row in range(width):
        x = 1 - row % 2
        tap = (x, row, 0)
        entry = (x, row, 1)
        if row >= half:
            column = 2 * (width - row)
            cross_x = column + row % 2
            bridge = (cross_x, row, 1)
            crossing = (cross_x, row, 2)
            approach = walk(entry, bridge)
        else:
            rank = half - 1 - row
            column = 2 * rank + 1
            if rank == 0:
                # Drive the bulb sideways from the block behind the tap.
                bridge = (x, row, 2)
                crossing = (column, row, 2)
                approach = (entry, bridge)
            elif rank == 1:
                # Step up before the short horizontal drive into the bridge.
                bridge = (column, row + 1, 1)
                crossing = (column, row + 1, 2)
                approach = walk(entry, (x, row + 1, 1), bridge)
            else:
                shoulder = row + 3 - row % 2
                if target is not None:
                    # Two rows preserve the crossing parity and add four
                    # observer ticks, split across the rise and the drop.
                    phase = (column - 1) // 2
                    nominal = 2 * shoulder + column - x + 1 - phase
                    steps = max(0, (target - nominal - 1) // 4)
                    shoulder += 2 * min(steps, (half - 1 - shoulder) // 2)
                bridge = (column, shoulder, 1)
                crossing = (column, shoulder, 2)
                approach = walk(entry, (column, row, 1), bridge)
        descent = walk(crossing, (column, crossing[1], 2), (column, -1, 2))
        result.append(Lane(tap, column, approach + descent, bridge, crossing))
    return sorted(result, key=lambda lane: lane.column)


def output_of(before: Position, observer: Position) -> Position:
    return tuple(2 * b - a for a, b in zip(before, observer, strict=True))


@dataclass(frozen=True)
class LaneTiming:
    lane: Lane
    shortcuts: tuple[Position, ...]
    phase: int
    latest: int

    @property
    def receiver_slack(self) -> int:
        return 3 if self.lane.return_bank else 0

    def fits(self, start: int) -> bool:
        nominal = self.latest + self.lane.receiver_delay
        return nominal - len(self.shortcuts) <= start <= nominal + self.receiver_slack


def timing_options(routes: list[Lane], width: int) -> list[LaneTiming]:
    phases = input_launch_phases(width)
    occupied = Counter(pos for lane in routes for pos in lane.path)
    if any(count != 1 for count in occupied.values()):
        raise ValueError("paths overlap")
    bridges = {lane.bridge for lane in routes}
    bridge_neighbors = {
        (x + dx, y + dy, z + dz)
        for x, y, z in bridges
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    }
    drives = Counter(
        output_of(prev, pos)
        for lane in routes
        for prev, pos in zip((lane.tap, *lane.path), lane.path)
        if pos not in (lane.bridge, lane.crossing)
    )

    def shortcut_sites(lane: Lane) -> list[Position]:
        return [
            c for a, b, c in zip((lane.tap, *lane.path), lane.path, lane.path[1:-1])
            if b not in (lane.bridge, lane.crossing)
            and c not in (lane.bridge, lane.crossing)
            and sum(c) % 2 == 0
            and output_of(a, b) == c
            and drives[c] == 1
            and c not in bridge_neighbors
        ]

    limits = []
    for lane in routes:
        sites = shortcut_sites(lane)
        phase = phases[lane.column - 1]
        latest = lane.tap[1] + lane.observer_delay - phase
        # Align the shortcut bands from the output edge inward. Within a
        # band, start at the end nearest the crossing.
        sites.sort(key=lambda p: (-p[2], abs(p[1] - lane.crossing[1]), -p[0]))
        limits.append(LaneTiming(lane, tuple(sites), phase, latest))

    return limits


def schedule(width: int) -> tuple[list[LaneTiming], int]:
    base = timing_options(route_lanes(width), width)
    start = max(
        timing.latest + timing.lane.receiver_delay - len(timing.shortcuts)
        for timing in base
    )
    # A shoulder raised by two rows adds four ticks. Test the nearby
    # target phases to select a shoulder layout.
    for offset in range(-3, 5):
        timings = timing_options(route_lanes(width, start + offset), width)
        if all(timing.fits(start) for timing in timings):
            return timings, start
    raise ValueError(f"{width} lanes cannot meet the receiver phases")


def receiver(lane: Lane, extra_delay: int) -> dict[Position, str]:
    """Build the receiver relative to the sending tap's z plane."""
    x = lane.column
    if not lane.return_bank:
        # The lower observer adds the tick formerly supplied by the
        # first tower block. The receiver drives its torch directly.
        return {
            (x, -3, 3): GREEN,
            (x, -4, 4): GREEN,
            (x, -3, 4): READER,
            (x, -3, 5): GREEN,
            (x, -2, 5): "minecraft:redstone_torch[lit=true]",
        }

    # The return bank carries power sideways, then up into the tower.
    link = "minecraft:redstone_wire[east=none,north=side,power=15,south=side,west=none]"
    if extra_delay:
        link = repeater("north", extra_delay, powered=True)
    return {
        (x, -4, 3): GREEN,
        (x, -3, 3): READER,
        (x, -3, 4): GREEN,
        (x, -3, 5): wall_torch("south"),
        (x, -4, 6): GREEN,
        (x, -3, 6): link,
        (x, -3, 7): GREEN,
        (x - 1, -3, 7): wall_torch("west", lit=False),
        (x - 1, -2, 7): GREEN,
        (x - 2, -2, 7): wall_torch("west"),
    }


def build_handoff(width: int, tap_z: int) -> tuple[dict[Position, str], dict]:
    timings, start = schedule(width)
    blocks: dict[Position, str] = {}
    manifest = []
    drives: Counter[Position] = Counter()
    shortcuts = set()

    def absolute(pos: Position) -> Position:
        x, y, z = pos
        return x, y, z + tap_z

    for timing in timings:
        lane = timing.lane
        x = lane.column
        nominal = timing.latest + lane.receiver_delay
        bulbs = timing.shortcuts[:max(0, nominal - start)]
        shortcuts.update(bulbs)
        # Extend the downcoming chain by one observer and put its bulb
        # at the shared receiver height.
        path = (*lane.path, (x, TERMINAL_Y + 1, 2))
        for prev, pos in zip((lane.tap, *path), path):
            if pos == lane.bridge:
                block = GRAY
            elif pos == lane.crossing or pos in bulbs:
                block = BULB
            else:
                direction = tuple(a - b for a, b in zip(prev, pos, strict=True))
                facing = OBSERVER_FACING[direction]
                if pos[2] == 2 and facing in ("north", "south"):
                    raise ValueError("a receiving-plane observer points at a rail")
                drives[output_of(prev, pos)] += 1
                block = f"minecraft:observer[facing={facing},powered=false]"
            blocks[absolute(pos)] = block

        terminal = (x, TERMINAL_Y, 2)
        blocks[absolute(terminal)] = BULB
        for pos, block in receiver(lane, max(0, start - nominal)).items():
            blocks[absolute(pos)] = block
        manifest.append({
            "source": absolute(lane.tap),
            "next_input": x - 1,
            "terminal_bulb": absolute(terminal),
            "tower_probe": absolute((x - 2, -2, 7) if lane.return_bank else (x, -2, 5)),
            "target_input_phase_rt": timing.phase,
            "tower_arrival_rt": start + timing.phase + 1,
        })

    if any(drives[pos] != 1 for pos in shortcuts):
        raise ValueError("a shortcut bulb has an unintended driver")
    for timing in timings:
        lane = timing.lane
        if drives[lane.bridge] != 1 or drives[lane.crossing]:
            raise ValueError(f"crossing has an unintended driver in column {lane.column}")
    return blocks, {
        "width": width, "frame_period_rt": 4, "frame_start_rt": start,
        "lanes": manifest,
    }
