import random

import pytest
from redstone import DIRECTIONS, Simulator, add

from mcnn_binary.argmax import ROWS, build_argmax
from mcnn_binary.display import (
    BAR,
    CENTER,
    LATENCY_RT,
    LEFT,
    PLANE,
    SEGMENTS,
    WIRES,
    add_display,
    segment_names,
)


def source_blocks(scores):
    return {(0, r, 1 + r % 2): s for r, s in enumerate(scores)}


def lamps(sim, blocks):
    """The lamps lit by a powered lamp, block or repeater next to them."""
    lit = set()
    for p, state in blocks.items():
        if "lamp" not in state:
            continue
        near = [add(p, d) for d in (*DIRECTIONS.values(), (0, 1, 0), (0, -1, 0))]
        if sim.driven(p) or any(sim.powered(q) for q in near if q in sim.solids):
            lit.add(p)
    return lit


def expected(scores, mirrored=False):
    """Lamps of the digit and of the bar."""
    top = max(scores)
    index = max(r for r, s in enumerate(scores) if s == top)
    digit = {
        (CENTER + x, y, PLANE)
        for place, name in segment_names(mirrored=mirrored).items()
        if top and name in SEGMENTS[index]
        for x, y in WIRES[place].lamps
    }
    return digit, {(LEFT - k, BAR, PLANE) for k in range(top)}


def split(lit):
    bar = {p for p in lit if p[1] == BAR}
    return lit - bar, bar


def one_hot(rows, row, value):
    return [value * (r == row) for r in range(rows)]


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_the_digit_changes_in_a_single_step(seed, mirrored):
    rnd = random.Random(seed)
    data = [[0] * ROWS]
    data += [one_hot(ROWS, 4 * seed + k, rnd.randint(1, 15)) for k in range(4)]
    data += [[rnd.randint(0, 15) for _ in range(ROWS)], [0] * ROWS]
    tower = add_display(build_argmax(data[0]), mirrored=mirrored)
    sim = Simulator(tower.blocks, source_blocks(data[0]))
    for old, new in zip(data, data[1:]):
        ports = []
        for t in range(ROWS + LATENCY_RT + 4):
            # The outputs settle one after the other from the bottom row up.
            sim.step(source_blocks([*new[: t + 1], *old[t + 1 :]][:ROWS]))
            digit, bar = split(lamps(sim, tower.blocks))
            arrived = t >= ROWS - 1 + LATENCY_RT
            shown = expected(new if arrived else old, mirrored)
            assert digit == shown[0], (old, new, t)
            ports.append((sim.out[tower.index], sim.out[tower.maximum]))
        assert bar == expected(new)[1]
        top = max(new)
        index = max(r for r, s in enumerate(new) if s == top) if top else 0
        assert {i for i, _ in ports[ROWS - 1 + tower.index_rt :]} == {index}
        assert {m for _, m in ports[ROWS - 1 + tower.maximum_rt :]} == {top}


@pytest.mark.parametrize("scores", [[0] * 16, [3, 9, 2], one_hot(16, 15, 15)])
def test_pasted_display_is_settled(scores):
    tower = add_display(build_argmax(scores))
    inputs = source_blocks(scores)
    sim = Simulator(tower.blocks, inputs)
    before = dict(sim.out), dict(sim.lit)
    pasted = {p for p, s in tower.blocks.items() if "lamp[lit=true" in s}
    assert split(pasted) == expected(scores)
    for _ in range(ROWS + LATENCY_RT):
        sim.step(inputs)
    assert (sim.out, sim.lit) == before


def test_mirrored_digit_swaps_left_and_right():
    for index in range(16):
        scores = one_hot(ROWS, index, 9)
        plain, _ = expected(scores)
        flipped = {(2 * CENTER - x, y, z) for x, y, z in plain}
        assert expected(scores, mirrored=True)[0] == flipped
