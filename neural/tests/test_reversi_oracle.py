"""Independent rule/label checks for the 4x4 exact teaching oracle."""

import random

import pytest
from mcnn_neural.search.reversi import Reversi, ReversiState
from mcnn_neural.search.reversi_oracle import (
    MAPS,
    BitReversi,
    BitState,
    ReversiOracle,
    canonical,
    transform,
)


@pytest.fixture(scope="module")
def oracle():
    solver = ReversiOracle()
    game = BitReversi()
    solver.value(game.initial().own, game.initial().other)
    return solver


def regular_state(state):
    cells = tuple(
        state.turn
        * (int(bool(state.own & (1 << i))) - int(bool(state.other & (1 << i))))
        for i in range(16)
    )
    return ReversiState(cells, state.turn)


def test_bitboard_matches_independent_array_rules(oracle):
    game = Reversi(4)
    fast = BitReversi()
    states = random.Random(710).sample(list(oracle.table), 500)
    for i, (own, other) in enumerate(states):
        bit = BitState(own, other, 1 if i % 2 else -1)
        array = regular_state(bit)
        assert fast.legal_moves(bit) == game.legal_moves(array)
        assert fast.features(bit) == list(game.features(array))
        assert fast.terminal_value(bit) == game.terminal_value(array)
        for move in fast.legal_moves(bit):
            assert regular_state(fast.play(bit, move)) == game.play(array, move)


def test_symmetry_preserves_values_and_permutes_action_labels(oracle):
    for own, other in random.Random(17).sample(list(oracle.table), 60):
        key = canonical(own, other)
        target = oracle.action_values(own, other)
        for mapping in MAPS:
            a, b = transform(own, mapping), transform(other, mapping)
            assert canonical(a, b) == key
            assert oracle.value(a, b) == oracle.value(own, other)
            expected = {
                mapping[m] if m < 16 else 16: value for m, value in target.items()
            }
            assert oracle.action_values(a, b) == expected


def brute(game, state):
    terminal = game.terminal_value(state)
    if terminal is not None:
        return round(16 * terminal)
    return max(-brute(game, game.play(state, move)) for move in game.legal_moves(state))


def test_oracle_matches_uncached_independent_endgame_search(oracle):
    candidates = [key for key in oracle.table if (key[0] | key[1]).bit_count() >= 12]
    game = Reversi(4)
    for own, other in random.Random(992).sample(candidates, 40):
        assert oracle.value(own, other) == brute(
            game, regular_state(BitState(own, other))
        )


def test_initial_full_solution_and_forced_pass(oracle):
    game = BitReversi()
    initial = game.initial()
    assert oracle.value(initial.own, initial.other) == -8
    state = BitState(2, 65532)
    assert game.legal_moves(state) == (16,)
    assert oracle.action_values(state.own, state.other) == {16: -16}
