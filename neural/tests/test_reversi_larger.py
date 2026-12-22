"""Cross-check generic bitboards and the native teacher with independent rules."""

import random
import shutil

import pytest
from mcnn_neural.search.reversi import Reversi
from mcnn_neural.search.reversi_bitboard import BitReversi, NativeTeacher


@pytest.mark.parametrize("size", [4, 6, 8])
def test_bitboards_match_array_games(size):
    game, reference = BitReversi(size), Reversi(size)
    rng = random.Random(500 + size)
    for _ in range(4):
        state, ref = game.initial(), reference.initial()
        for _ in range(2 * size * size):
            assert game.legal_moves(state) == reference.legal_moves(ref)
            assert game.features(state) == reference.features(ref)
            assert game.terminal_value(state) == reference.terminal_value(ref)
            if not game.legal_moves(state):
                break
            move = rng.choice(game.legal_moves(state))
            state, ref = game.play(state, move), reference.play(ref, move)
        else:
            pytest.fail("game failed to terminate")


def brute(game, state):
    terminal = game.terminal_value(state)
    if terminal is not None:
        return terminal * game.pass_move
    return max(-brute(game, game.play(state, m)) for m in game.legal_moves(state))


@pytest.mark.skipif(not shutil.which("g++"), reason="native teacher requires g++")
@pytest.mark.parametrize("size", [4, 6, 8])
def test_native_endgame_matches_independent_brute_force(size):
    game, reference = BitReversi(size), Reversi(size)
    teacher = NativeTeacher(game, depth=2, exact_empty=6)
    rng = random.Random(800 + size)
    for _ in range(3):
        state, ref = game.initial(), reference.initial()
        while (
            game.legal_moves(state)
            and size * size - (state.own | state.other).bit_count() > 5
        ):
            move = rng.choice(game.legal_moves(state))
            state, ref = game.play(state, move), reference.play(ref, move)
        q = teacher.q(state)
        assert set(q) == set(reference.legal_moves(ref))
        for m, v in q.items():
            assert v == pytest.approx(-brute(reference, reference.play(ref, m)))


def test_terminal_empty_cells_are_not_awarded():
    game = BitReversi(8)
    from mcnn_neural.search.reversi_bitboard import Board

    assert game.terminal_value(Board(1, 0)) == 1 / 64


@pytest.mark.parametrize("size", [0, 5, 10, True])
def test_invalid_bitboard_size(size):
    with pytest.raises(ValueError):
        BitReversi(size)


@pytest.mark.skipif(not shutil.which("g++"), reason="native teacher requires g++")
@pytest.mark.parametrize("size", [4, 6, 8])
def test_bounded_transpositions_preserve_full_window_scores(size):
    game = BitReversi(size)
    uncached = NativeTeacher(game, depth=4, exact_empty=6)
    cached = NativeTeacher(game, depth=4, exact_empty=6, cached=True)
    rng = random.Random(8391 + size)
    state = game.initial()
    positions = []
    while game.legal_moves(state):
        if rng.random() < 0.5:
            positions.append(state)
        state = game.play(state, rng.choice(game.legal_moves(state)))
    for state in positions:
        assert cached.q(state) == pytest.approx(uncached.q(state), abs=1e-10)
    # Generation changes must isolate queries with different depth/rules sizes.
    other_depth = NativeTeacher(game, depth=2, exact_empty=4, cached=True)
    reference = NativeTeacher(game, depth=2, exact_empty=4)
    assert other_depth.q(game.initial()) == pytest.approx(reference.q(game.initial()))
    assert cached.q(game.initial()) == pytest.approx(uncached.q(game.initial()))
