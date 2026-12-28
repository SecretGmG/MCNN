"""Independent pulse-topology checks, including power through observer blocks."""

from collections import defaultdict
from heapq import heappop, heappush

import pytest

from mcnn_binary.v2.input_guard import build_input_guard
from mcnn_binary.v2.input_screen import (
    AIR,
    BLUE,
    BULB,
    DIRECTIONS,
    _downward_states,
    _validate_isolation,
    build_input_screen,
)


def offset(pos, direction, sign=1):
    return tuple(a + sign * b for a, b in zip(pos, direction, strict=True))


def facing(state):
    return DIRECTIONS[state.split("facing=")[1].split(",")[0]]


def bulb(state):
    return state.startswith("minecraft:waxed_copper_bulb[")


def observer(state):
    return state.startswith("minecraft:observer[")


def signal_graph(screen, guard):
    """Reconstruct ownership from geometry rather than builder internals."""
    blocks = screen.blocks
    owners = {}
    for logical, pixel in enumerate(screen.pixels):
        x, y, z = pixel.position
        pin = guard.ports[pixel.lane].data
        col, low, end = pin
        positions = [(c, y, z) for c in range(x + 1, col + 1)]
        positions += [(col, level, z) for level in range(y - 1, low, -1)]
        positions += [(col, low, depth) for depth in range(z, end + 1)]
        positions.append(pixel.position)
        for pos in positions:
            assert pos not in owners
            owners[pos] = logical
    edges = defaultdict(list)
    drivers = defaultdict(set)
    for pos, state in blocks.items():
        if not observer(state):
            continue
        front = offset(pos, facing(state))
        edges[front].append((pos, 1))
        assert owners[front] == owners[pos]
        target = offset(pos, facing(state), -1)
        target_state = blocks.get(target, guard.blocks.get(target, AIR))
        affected = [target] if bulb(target_state) else []
        if target_state.endswith("_concrete") or observer(target_state):
            affected += [
                offset(target, d)
                for d in DIRECTIONS.values()
                if bulb(blocks.get(offset(target, d), AIR))
            ]
        for other in affected:
            assert owners[other] == owners[pos], (pos, other)
            drivers[other].add(pos)
            edges[pos].append((other, 0))
    assert all(len(drivers[p]) == 1 for p, state in blocks.items() if bulb(state))
    return owners, edges


@pytest.mark.parametrize(
    "rows,columns",
    ((1, 4), (2, 2), (2, 4), (4, 3), (4, 4), (6, 6), (10, 10), (12, 12)),
)
def test_every_edit_reaches_only_its_own_footer_once(rows, columns):
    guard = build_input_guard(rows * columns)
    screen = build_input_screen(rows, columns, guard)
    owners, edges = signal_graph(screen, guard)
    active = defaultdict(set)
    for pos, state in screen.blocks.items():
        if observer(state) or bulb(state):
            active[owners[pos]].add(pos)
    for logical, pixel in enumerate(screen.pixels):
        pending = [(0, pixel.position)]
        seen = {}
        while pending:
            t, pos = heappop(pending)
            assert owners[pos] == logical
            assert pos not in seen, ("duplicate pulse path", pos)
            seen[pos] = t
            for target, delay in edges.get(pos, []):
                heappush(pending, (t + delay, target))
        assert active[logical] <= seen.keys()
        assert seen[pixel.bulb] + 1 == pixel.delay_rt
    # Every footer is anchored to the same z phase, independent of lane length.
    for pixel in screen.pixels:
        pin = guard.ports[pixel.lane].data
        x, y, z = pin
        # The column next to the guard drops straight onto that block instead.
        if pixel.position[2] != z - 2:
            assert observer(screen.blocks[(x, y, z - 2)])
        assert "lit=false" in screen.blocks[pixel.bulb]


def test_one_air_block_separates_the_screen_from_the_guard():
    guard = build_input_guard(12)
    screen = build_input_screen(3, 4, guard)
    assert max(p.position[2] for p in screen.pixels) == -2
    front = {
        p for p, state in guard.blocks.items() if p[2] < 0 and state != "minecraft:air"
    }
    assert not front
    assert {p for p in screen.blocks if p[2] == -1} == {p.bulb for p in screen.pixels}


@pytest.mark.parametrize("length", range(6, 50))
def test_vertical_tail_never_requires_a_full_observer_chain(length):
    states = _downward_states(length)
    assert len(states) == length
    assert observer(states[0]) and observer(states[-1])
    assert sum(map(observer, states)) == (length - 1 + 2) // 3 + 1


def test_validator_rejects_solid_power_leaking_into_another_lane():
    a = (0, 0, 0)
    solid = (0, 0, 1)
    own = (0, 0, 2)
    foreign = (1, 0, 1)
    blocks = {
        a: "minecraft:observer[facing=north,powered=false]",
        solid: BLUE,
        own: BULB,
        foreign: BULB,
    }
    owners = {a: 0, solid: 0, own: 0, foreign: 1, (0, 0, -1): 0}
    with pytest.raises(ValueError, match="share power"):
        _validate_isolation(blocks, owners, {(0, 0, -1)}, lambda _: AIR)


def test_validator_rejects_an_observer_powering_a_neighbor_bulb_through_an_observer():
    a = (0, 0, 0)
    middle = (0, 0, 1)
    own = (0, 0, 2)
    foreign = (1, 0, 1)
    blocks = {
        a: "minecraft:observer[facing=north,powered=false]",
        middle: "minecraft:observer[facing=north,powered=false]",
        own: BULB,
        foreign: BULB,
    }
    owners = {a: 0, middle: 0, own: 0, foreign: 1, (0, 0, -1): 0}
    with pytest.raises(ValueError, match="share power"):
        _validate_isolation(blocks, owners, {(0, 0, -1)}, lambda _: AIR)


def test_validator_rejects_external_observers_reading_or_powering_a_lane():
    g = build_input_guard(16)
    screen = build_input_screen(4, 4, g)
    # This may be another screen footer in a dense grid; use an isolated
    # upper transport bulb instead so the external block is outside the route.
    p = next(
        p
        for p, s in screen.blocks.items()
        if bulb(s) and (p[0], p[1] + 1, p[2]) not in screen.blocks
    )
    external = (p[0], p[1] + 1, p[2])
    with pytest.raises(ValueError, match="external observer"):
        build_input_screen(
            4,
            4,
            g,
            surrounding_block=lambda q: (
                "minecraft:observer[facing=down,powered=false]"
                if q == external
                else g.blocks.get(q, AIR)
            ),
        )
