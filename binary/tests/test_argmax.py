import random

import pytest
from redstone import Simulator

from mcnn_binary.argmax import LATENCY_RT, ROWS, build_argmax
from mcnn_binary.snake import assemble


def frames(rows, count, seed):
    rnd = random.Random(seed)
    yield [0] * rows
    for k in range(count):
        low = rnd.randint(1, 14)
        yield [
            [rnd.randint(0, 15) for _ in range(rows)],
            [rnd.choice([0, 0, rnd.randint(1, 15)]) for _ in range(rows)],
            [rnd.choice([low, low + 1]) for _ in range(rows)],
            [15 * (r == low % rows) for r in range(rows)],
            [0] * rows,
        ][k % 5]


def source_blocks(scores):
    """The blocks which the output comparators power, staggered by row."""
    return {(0, r, 1 + r % 2): s for r, s in enumerate(scores)}


def expected(scores):
    top = max(scores)
    return top, max(r for r, s in enumerate(scores) if s == top) if top else 0


@pytest.mark.parametrize("rows", range(1, ROWS + 1))
def test_rippling_frames_reach_the_top_as_one_wave(rows):
    period = 3  # The machine sends a frame every 2.5 RT.
    data = list(frames(rows, 40, rows))
    tower = build_argmax(data[0])
    sim = Simulator(tower.blocks, source_blocks(data[0]))
    history = []
    for t in range(len(data) * period + 2 * ROWS):
        frame = [min(max(0, (t - r) // period), len(data) - 1) for r in range(rows)]
        sim.step(source_blocks([data[k][r] for r, k in enumerate(frame)]))
        history.append((sim.out[tower.maximum], sim.out[tower.index]))
    for k, scores in enumerate(data):
        top, index = expected(scores)
        for t in range(k * period, (k + 1) * period):
            # Both results switch in the same tick. Short towers continue above.
            assert history[t + ROWS - 1 + LATENCY_RT] == (top, index)


@pytest.mark.parametrize("rows", [1, 5, 16])
def test_pasted_state_is_settled(rows):
    scores = [(5 * r + 3) % 16 for r in range(rows)]
    tower = build_argmax(scores)
    inputs = source_blocks(scores)
    sim = Simulator(tower.blocks, inputs)
    before = dict(sim.out)
    for _ in range(ROWS + 6):
        sim.step(inputs)
    assert sim.out == before
    assert (sim.out[tower.maximum], sim.out[tower.index]) == expected(scores)


def test_rejects_unsupported_outputs():
    with pytest.raises(ValueError, match="16"):
        build_argmax([0] * 17)
    with pytest.raises(ValueError, match="analog"):
        assemble([([[1] * 4], [0])], argmax=True)
