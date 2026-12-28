"""Route an editable block-placement screen to the folded guard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..hardware import Position, comparator
from .input_guard import InputGuard

BLUE = "minecraft:blue_concrete"
BULB = "minecraft:waxed_copper_bulb[lit=false,powered=false]"
AIR = "minecraft:air"
DIRECTIONS = {
    "west": (-1, 0, 0),
    "east": (1, 0, 0),
    "down": (0, -1, 0),
    "up": (0, 1, 0),
    "north": (0, 0, -1),
    "south": (0, 0, 1),
}


def screen_input_order(rows: int, columns: int, *, east_facing: bool = False) -> tuple[int, ...]:
    """Logical pixel at each tower. Looking west reverses the visible Z axis."""
    def logical(i):
        row, column = divmod(i ^ 1, columns)
        if not east_facing:
            row = rows - 1 - row
        return row * columns + columns - 1 - column

    return tuple(logical(i) for i in range(rows * columns))


def _downward_states(length: int):
    """Fast isolated 3-block repeats, with at most two 2-block tail steps.

    Start and end with observers so both bends have a deliberate driver.
    Each gap is O/solid/bulb/O or O/bulb/O; no observer powers another
    observer beside a bulb. Two-block steps correct the length modulo three.
    """
    distance = length - 1
    short = (0, 2, 1)[distance % 3]
    long = (distance - 2 * short) // 3
    if long < 0:
        raise ValueError("screen drop is too short")
    result = ["minecraft:observer[facing=up,powered=false]"]
    for step in [3] * long + [2] * short:
        if step == 3:
            result.append(BLUE)
        result.extend((BULB, "minecraft:observer[facing=up,powered=false]"))
    return result


def _validate_isolation(blocks, owners, editable, surrounding_block):
    """Reject foreign observation/power paths, including through solid targets."""

    def state(pos):
        return blocks[pos] if pos in blocks else surrounding_block(pos)

    def bulb(value):
        return value.startswith("minecraft:waxed_copper_bulb[")

    def observer(value):
        return value.startswith("minecraft:observer[")

    def offset(pos, direction, sign=1):
        return tuple(a + sign * b for a, b in zip(pos, direction, strict=True))

    drivers = {pos: set() for pos, value in blocks.items() if bulb(value)}
    for pos, value in blocks.items():
        if not observer(value):
            continue
        direction = DIRECTIONS[value.split("facing=", 1)[1].split(",", 1)[0]]
        front = offset(pos, direction)
        if owners.get(front) != owners[pos] or (
            front not in editable and not (bulb(state(front)) or observer(state(front)))
        ):
            raise ValueError(f"screen observer reads outside its lane at {pos}")
        back = offset(pos, direction, -1)
        target = state(back)
        affected = [back] if bulb(target) else []
        if target.endswith("_concrete") or observer(target):
            affected += [
                offset(back, d)
                for d in DIRECTIONS.values()
                if bulb(state(offset(back, d)))
            ]
        elif target != AIR and not bulb(target):
            raise ValueError(f"screen observer drives an unexpected block at {back}")
        for other in affected:
            if owners.get(other) != owners[pos]:
                raise ValueError(f"screen lanes share power at {other}")
            drivers[other].add(pos)
    if any(len(sources) != 1 for sources in drivers.values()):
        raise ValueError("screen bulb does not have exactly one pulse driver")
    # A neighboring external observer must neither read a transport state nor
    # point straight into a bulb. Copper bulbs do not conduct sideways power.
    for pos, value in blocks.items():
        if not (bulb(value) or observer(value)):
            continue
        for direction in DIRECTIONS.values():
            other = offset(pos, direction)
            if other in blocks:
                continue
            external = state(other)
            if observer(external):
                facing = DIRECTIONS[external.split("facing=", 1)[1].split(",", 1)[0]]
                if offset(other, facing) == pos or (
                    bulb(value) and offset(other, facing, -1) == pos
                ):
                    raise ValueError(
                        f"screen lane interacts with an external observer at {other}"
                    )


@dataclass(frozen=True)
class ScreenPixel:
    row: int
    column: int
    position: Position
    bulb: Position
    lane: int
    delay_rt: int


@dataclass(frozen=True)
class InputScreen:
    blocks: dict[Position, str]
    pixels: tuple[ScreenPixel, ...]
    physical_to_logical: tuple[int, ...]
    facing: str = "west"

    def manifest(self):
        return {
            "pixel_on": f"Place an ordinary inert solid block against the {self.facing}-facing observer.",
            "pixel_off": "Remove that block.",
            "pixel_order": "Rows from top to bottom, columns from left to right facing the screen.",
            "physical_to_logical_inputs": self.physical_to_logical,
            "wiring_pattern": "aligned_footer_with_isolated_three_block_drops",
            "lane_power_topology_checked": True,
            "terminal_bulb_lit_means": "drawn pixel / powered rail / physical network input 0",
            "longest_pixel_path_rt": max(p.delay_rt for p in self.pixels),
            "pixels": [
                {
                    "row": p.row,
                    "column": p.column,
                    "logical_input": logical,
                    "position": p.position,
                    "guard_lane": p.lane,
                    "terminal_bulb": p.bulb,
                    "pixel_to_data_rt": p.delay_rt,
                }
                for logical, p in enumerate(self.pixels)
            ],
        }


def build_input_screen(
    rows: int,
    columns: int,
    guard: InputGuard,
    *,
    bottom: int = 18,
    east_facing: bool = False,
    surrounding_block: Callable[[Position], str] | None = None,
) -> InputScreen:
    if min(rows, columns) < 1 or rows * columns != len(guard.ports):
        raise ValueError("input screen dimensions must match the guarded input width")

    blocks: dict[Position, str] = {}
    pixels = []
    order = screen_input_order(rows, columns, east_facing=east_facing)
    # Invert the same permutation used by the weight compiler.
    ports = [0] * len(order)
    for physical, logical in enumerate(order):
        ports[logical] = physical
    owners = {}
    editable = set()
    # The rows start level with the end of the compute wall.
    face_x = len(order) - 1 if east_facing else 0
    step = -1 if east_facing else 1
    facing = "east" if east_facing else "west"
    reader = f"minecraft:observer[facing={facing},powered=false]"
    # One block of air separates the screen from the guard.
    first_z = -columns - 1

    def place(pos: Position, state: str):
        if pos in blocks:
            raise ValueError(f"screen routes overlap at {pos}")
        blocks[pos] = state
        owners[pos] = len(pixels)

    for row in range(rows):
        y = bottom + rows - 1 - row
        for column in range(columns):
            z = first_z + (columns - 1 - column if east_facing else column)
            physical = ports[row * columns + column]
            port = guard.ports[physical]
            lane = port.data[0]
            pin_x, pin_y, pin_z = port.data
            terminal_z = pin_z - 1
            turn_y = pin_y
            pixel = (face_x - step, y, z)
            bulb = (pin_x, pin_y, terminal_z)
            delay = 1  # Comparator at the guard pin.

            # Preserve the aligned O/solid/bulb screen rows from the template.
            for index, x in enumerate(range(face_x, lane + step, step)):
                value = (reader, BLUE, BULB)[index % 3]
                if x == lane and value == BLUE:
                    value = reader
                place((x, y, z), value)
                delay += value.startswith("minecraft:observer[")

            vertical = tuple((lane, level, z) for level in range(y - 1, turn_y, -1))
            for pos, value in zip(
                vertical,
                _downward_states(len(vertical)),
                strict=True,
            ):
                place(pos, value)
                delay += value.startswith("minecraft:observer[")

            # Anchor every footer lane to the SAME z phase. Odd-distance
            # bends keep a powered solid; even-distance bends use a bulb.
            # Every solid then has only its own intended bulb beside it.
            corner = BULB if (terminal_z - z) % 2 == 0 else BLUE
            place((lane, turn_y, z), corner)
            for depth in range(z + 1, terminal_z):
                value = (
                    "minecraft:observer[facing=north,powered=false]"
                    if (terminal_z - depth) % 2
                    else BULB
                )
                place((lane, turn_y, depth), value)
                delay += value.startswith("minecraft:observer[")

            # All bulbs start off. Drawing lights the terminal, suppressing
            # the rail's sampling event. The exporter complements the first
            # affine's inputs so physical zero still means a drawn pixel.
            place(bulb, BULB)
            place(port.data, comparator("north", subtract=False, signal=0))
            editable.add(pixel)
            owners[pixel] = len(pixels)
            pixels.append(ScreenPixel(row, column, pixel, bulb, physical, delay))

    if surrounding_block is None:
        def surrounding_block(pos):
            return guard.blocks.get(pos, AIR)
    _validate_isolation(blocks, owners, editable, surrounding_block)
    return InputScreen(blocks, tuple(pixels), order, facing)
