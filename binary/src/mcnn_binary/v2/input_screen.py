"""Route an editable block-placement screen to the folded guard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from ..hardware import Position, comparator
from .input_guard import InputGuard

BLUE = "minecraft:blue_concrete"
BULB = "minecraft:waxed_copper_bulb[lit=false,powered=false]"
AIR = "minecraft:air"
DIRECTIONS = {
    "west": (-1, 0, 0), "east": (1, 0, 0),
    "down": (0, -1, 0), "up": (0, 1, 0),
    "north": (0, 0, -1), "south": (0, 0, 1),
}
NORTH_OBSERVER = "minecraft:observer[facing=north,powered=false]"


def screen_input_order(rows: int, columns: int) -> tuple[int, ...]:
    return tuple(reversed(range(rows * columns)))


def _compact_horizontal(
    blocks: dict[Position, str],
    points: tuple[Position, ...],
    surrounding_block: Callable[[Position], str],
) -> int:
    """Replace two straight relays with a solid block and its isolated bulb."""

    def isolated(pos: Position, allowed: tuple[Position, ...]) -> bool:
        for dx, dy, dz in DIRECTIONS.values():
            neighbor = (pos[0] + dx, pos[1] + dy, pos[2] + dz)
            if neighbor in allowed:
                continue
            state = blocks.get(neighbor)
            if state is None:
                state = surrounding_block(neighbor)
            if state == AIR:
                continue
            if not state.startswith("minecraft:observer["):
                return False
            facing = state.split("facing=", 1)[1].split(",", 1)[0]
            # A new solid or bulb must neither receive a pulse from nor
            # be watched by a neighboring lane's observer.
            if DIRECTIONS[facing] in ((dx, dy, dz), (-dx, -dy, -dz)):
                return False
        return True

    saved = 0
    for driver, solid, bulb, reader in zip(points, points[1:], points[2:], points[3:]):
        if any(blocks[pos] != NORTH_OBSERVER for pos in (driver, solid, bulb, reader)):
            continue
        if isolated(solid, (driver, bulb)) and isolated(bulb, (solid, reader)):
            blocks[solid] = BLUE
            blocks[bulb] = BULB
            saved += 2
    return saved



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

    def manifest(self):
        return {
            "pixel_on": "Place an ordinary inert solid block against the west-facing observer.",
            "pixel_off": "Remove that block.",
            "pixel_order": "Rows from top to bottom, columns from left to right facing the screen.",
            "physical_to_logical_inputs": self.physical_to_logical,
            "longest_pixel_path_rt": max(p.delay_rt for p in self.pixels),
            "pixels": [
                {
                    "row": p.row, "column": p.column, "logical_input": logical, "position": p.position,
                    "guard_lane": p.lane, "terminal_bulb": p.bulb,
                    "pixel_to_data_rt": p.delay_rt,
                }
                for logical, p in enumerate(self.pixels)
            ],
        }


def build_input_screen(
    rows: int, columns: int, guard: InputGuard, *, bottom: int = 18,
    surrounding_block: Callable[[Position], str] | None = None,
) -> InputScreen:
    if min(rows, columns) < 1 or rows * columns != len(guard.ports):
        raise ValueError("input screen dimensions must match the guarded input width")

    blocks: dict[Position, str] = {}
    pixels = []
    order = screen_input_order(rows, columns)
    horizontal = []
    # In screen.schem the face starts at x=0 and the compute wall at x=3.
    # Keep that offset. Each higher screen row takes the next group of
    # drop columns, and the diagonal within a row reverses its z order.
    face_x = -3
    first_z = -columns - 2

    def place(pos: Position, state: str):
        if pos in blocks:
            raise ValueError(f"screen routes overlap at {pos}")
        blocks[pos] = state

    for row in range(rows):
        y = bottom + rows - 1 - row
        for column in range(columns):
            z = first_z + column
            lane = (rows - 1 - row) * columns + columns - 1 - column
            port = guard.ports[lane]
            pin_x, pin_y, pin_z = port.data
            returning = pin_z > 0
            terminal_z = pin_z + (1 if returning else -1)
            turn_y = -2 if returning else pin_y
            pixel = (face_x - 1, y, z)
            bulb = (pin_x, pin_y, terminal_z)
            delay = 1  # Comparator at the guard pin.

            def segment(points, facing, *, packed=True, compact=False):
                nonlocal delay
                points = tuple(points)
                if compact:
                    horizontal.append((len(pixels), points))
                observer = f"minecraft:observer[facing={facing},powered=false]"
                for i, pos in enumerate(points):
                    state = (observer, BLUE, BULB)[i % 3] if packed else observer
                    if i == len(points) - 1 and state == BLUE:
                        state = observer
                    place(pos, state)
                    delay += state == observer

            segment(((x, y, z) for x in range(face_x, lane + 1)), "west")
            segment(((lane, level, z) for level in range(y - 1, -1, -1)), "up")
            # The last downward observer powers blue concrete, then
            # the bulb alongside it carries the pulse toward the guard.
            segment(((lane, level, z) for level in range(-1, turn_y, -1)), "up", packed=False)
            place((lane, turn_y, z), BLUE)
            place((lane, turn_y, z + 1), BULB)

            if returning and pin_y == -3:
                # Four-column repeat, upper socket. Cross the guard at
                # y=-2, then turn west and south over the terminal bulb.
                segment(((lane, turn_y, depth) for depth in range(z + 2, 5)),
                        "north", packed=False, compact=True)
                place((lane, turn_y, 5), BULB)
                segment(((pin_x, turn_y, 5),), "east", packed=False)
                segment(((pin_x, turn_y, 6),), "north", packed=False)
                place((pin_x, turn_y, 7), BLUE)
                place(bulb, BULB)
            elif returning:
                # Four-column repeat, lower socket. Continue past the
                # turn above, then drop beside the lower terminal bulb.
                segment(((lane, turn_y, depth) for depth in range(z + 2, terminal_z + 1)),
                        "north", packed=False, compact=True)
                segment(((lane, level, terminal_z) for level in range(turn_y - 1, pin_y, -1)),
                        "up", packed=False)
                place((lane, pin_y, terminal_z), BLUE)
                place(bulb, BULB)
            elif terminal_z != z + 1:
                segment(((lane, turn_y, depth) for depth in range(z + 2, terminal_z)),
                        "north", packed=False, compact=True)
                place(bulb, BULB)
            place((pin_x, pin_y - 1, pin_z), BLUE)
            place(port.data, comparator("south" if returning else "north", subtract=False, signal=0))
            pixels.append(ScreenPixel(row, column, pixel, bulb, lane, delay))

    if surrounding_block is None:
        surrounding_block = lambda pos: guard.blocks.get(pos, AIR)
    for pixel_index, points in horizontal:
        saved = _compact_horizontal(blocks, points, surrounding_block)
        pixel = pixels[pixel_index]
        pixels[pixel_index] = replace(pixel, delay_rt=pixel.delay_rt - saved)
    return InputScreen(blocks, tuple(pixels), order)
