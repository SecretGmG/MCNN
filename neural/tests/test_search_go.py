"""The optimized Go adapter must match the independent array rules exactly."""

import random

import pytest
from mcnn.tasks.go import GoBoard
from mcnn_neural.search import SearchConfig, search
from mcnn_neural.search.go import Go, GoHeuristic, GoState, area_margin, position_key


def assert_same(game, state, reference):
    assert state.turn == reference.turn and state.passes == reference.consecutive_passes
    cells = [
        int(bool(state.black & (1 << i))) - int(bool(state.white & (1 << i)))
        for i in range(25)
    ]
    assert cells == reference.cells
    assert game.legal_moves(state) == tuple(reference.legal_moves())
    assert area_margin(state.black, state.white) == reference.raw_area_margin()
    expected = (
        [int(c == state.turn) for c in cells]
        + [int(c == -state.turn) for c in cells]
        + [int(state.passes == 1), 0]
    )
    assert game.features(state) == expected


def test_random_games_match_reference_and_keep_parents_immutable():
    game = Go()
    rng = random.Random(19387)
    for _ in range(12):
        state = game.initial()
        reference = GoBoard(5)
        for _ in range(80):
            assert_same(game, state, reference)
            if state.passes >= 2:
                break
            choices = game.legal_moves(state)
            move = rng.choice(choices)
            before = (state.black, state.white, state.turn, state.passes, state.seen)
            child = game.play(state, move)
            reference.play(move)
            assert before == (
                state.black,
                state.white,
                state.turn,
                state.passes,
                state.seen,
            )
            state = child
        assert_same(game, state, reference)


def test_capture_suicide_and_history_dependent_legality():
    game = Go()
    black = sum(1 << i for i in (7, 11, 13))
    white = 1 << 12
    state = GoState(black, white, 1, 0, frozenset({position_key(black, white)}))
    child = game.play(state, 17)
    assert child.white == 0 and child.black.bit_count() == 4
    forbidden = GoState(
        black, white, 1, 0, state.seen | {position_key(child.black, child.white)}
    )
    assert game.features(forbidden) == game.features(state)
    assert 17 not in game.legal_moves(forbidden) and 17 in game.legal_moves(state)
    with pytest.raises(ValueError, match="illegal"):
        game.play(forbidden, 17)
    surrounded = GoState(0, sum(1 << i for i in (7, 11, 13, 17)))
    assert 12 not in game.legal_moves(surrounded)


def test_passes_and_raw_terminal_area():
    game = Go()
    root = game.initial()
    once = game.play(root, 25)
    twice = game.play(once, 25)
    assert once.passes == 1 and game.features(once)[50] == 1
    assert game.terminal_value(once) is None
    assert game.terminal_value(twice) == 0 and game.legal_moves(twice) == ()
    with pytest.raises(ValueError):
        game.play(twice, 0)
    occupied = game.play(root, 12)
    assert area_margin(occupied.black, occupied.white) == 25
    terminal = game.play(game.play(occupied, 25), 25)
    assert game.terminal_value(terminal) == -1


def test_search_and_replay_with_exact_go_rules():
    game = Go()
    moves = (12, 7, 11, 13)
    state = game.replay(moves)
    result = search(game, GoHeuristic(game), state, SearchConfig((3, 2), 2))
    assert result.move in game.legal_moves(state)
    assert result.stats.frontier_slots == 6
