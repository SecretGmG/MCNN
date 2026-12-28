"""Independent clock-bus timing and folded input-interface checks."""

from heapq import heappop, heappush

import pytest

from mcnn_binary.v2.folded import input_launch_phases
from mcnn_binary.v2.input_guard import _aligned, _cell, _template, build_input_guard
from mcnn_binary.v2.input_screen import build_input_screen, screen_input_order

DIRECTIONS = {
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "north": (0, 0, -1),
    "south": (0, 0, 1),
}


def bus_arrivals(guard):
    """Trace repeater rear-to-front delays and the dust/solid turn independently."""
    blocks = {p: s for p, s in guard.blocks.items() if p[1] == -10 and p[2] in (3, 4)}
    readers = {}
    for p, state in blocks.items():
        if state.startswith("minecraft:repeater["):
            dx, _, dz = DIRECTIONS[state.split("facing=")[1].split(",")[0]]
            rear = (p[0] + dx, p[1], p[2] + dz)
            front = (p[0] - dx, p[1], p[2] - dz)
            delay = 2 * int(state.split("delay=")[1].split(",")[0])
            readers.setdefault(rear, []).append((front, delay))
    times = {guard.clock: 0}
    pending = [(0, guard.clock)]
    while pending:
        tick, p = heappop(pending)
        if times[p] != tick:
            continue
        edges = list(readers.get(p, []))
        for dx, _, dz in DIRECTIONS.values():
            q = (p[0] + dx, p[1], p[2] + dz)
            a, b = blocks.get(p, ""), blocks.get(q, "")
            if (
                a.endswith("_concrete") and b.startswith("minecraft:redstone_wire[")
            ) or (a.startswith("minecraft:redstone_wire[") and b.endswith("_concrete")):
                edges.append((q, 0))
        for q, delay in edges:
            arrival = tick + delay
            if arrival < times.get(q, float("inf")):
                times[q] = arrival
                heappush(pending, (arrival, q))
    return times


@pytest.mark.parametrize("width", (4, 8, 12, 16, 20, 32, 100, 144, 256))
def test_repeater_bus_matches_every_folded_input_phase(width):
    guard = build_input_guard(width)
    times = bus_arrivals(guard)
    for i, phase in enumerate(input_launch_phases(width)):
        tap = (i ^ 1, -10, 3 if i % 2 == 0 else 4)
        assert times[tap] == guard.ports[i].clock_tap_gt == 4 + 2 * phase
    out = (width - 1, -10, 3)
    ret = (width - 2, -10, 4)
    assert times[ret] - times[out] == 12
    # Each turn repeater's output is reached in successive 2-GT steps.
    arrivals = []
    for p in guard.turnaround:
        state = guard.blocks[p]
        facing = DIRECTIONS[state.split("facing=")[1].split(",")[0]]
        output = tuple(a - b for a, b in zip(p, facing, strict=True))
        arrivals.append(times[output] - times[out])
    assert arrivals == [2, 4, 6, 8, 10, 12]
    assert guard.manifest()["clock_period_gt"] == 5


@pytest.mark.parametrize("width", (4, 8, 12, 144))
def test_cells_source_and_north_facing_ports_preserve_template(width):
    guard = build_input_guard(width)
    for start in range(0, width, 2):
        for (x, y, z), state in _cell().items():
            assert guard.blocks[start + x, y, z] == state
    for p, state in _template().items():
        if p[0] <= 5:
            assert guard.blocks[_aligned(p)] == state
    for i, port in enumerate(guard.ports):
        assert port.data == (i ^ 1, -10, 0)
        assert port.data not in guard.blocks
        assert guard.blocks[port.input_block].endswith("_concrete")
        x, y, z = port.input_block
        assert "ascending_south" in guard.blocks[x, y + 1, z]
        assert guard.blocks[x, y - 1, z - 1].endswith("_concrete")
        _, _, out_z = port.output
        assert guard.blocks[i ^ 1, -2, out_z] == "minecraft:redstone_torch[lit=true]"
    assert guard.blocks[guard.run_switch].endswith("powered=false]")
    assert max(x for x, _, _ in guard.blocks) == width + 5


@pytest.mark.parametrize("width", (-4, 0, 1, 2, 6, True, 8.0))
def test_reject_invalid_width(width):
    with pytest.raises(ValueError):
        build_input_guard(width)


@pytest.mark.parametrize(
    "rows,columns", ((2, 2), (2, 4), (3, 4), (4, 4), (10, 10), (12, 12))
)
def test_screen_blank_polarity_and_input_order(rows, columns):
    guard = build_input_guard(rows * columns)
    screen = build_input_screen(rows, columns, guard)
    assert not screen.blocks.keys() & guard.blocks.keys()
    for logical, pixel in enumerate(screen.pixels):
        port = guard.ports[pixel.lane]
        x, y, z = port.data
        assert screen_input_order(rows, columns)[pixel.lane] == logical
        assert x == rows * columns - 1 - logical
        assert pixel.bulb == (x, y, z - 1)
        assert "lit=false" in screen.blocks[pixel.bulb]
        assert (
            "comparator[facing=north,mode=compare,powered=false]"
            in screen.blocks[port.data]
        )
        assert "OutputSignal:0" in screen.blocks[port.data]
        # The nearest column drops onto this block without a footer run.
        footer = "concrete" if pixel.position[2] == z - 2 else "observer[facing=north"
        assert footer in screen.blocks[x, y, z - 2]
