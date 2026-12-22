import random

import pytest
from mcnn_neural.search import SearchConfig, search
from mcnn_neural.search.reversi import Reversi, ReversiHeuristic, ReversiState


@pytest.mark.parametrize("size,legal", [(4, (1, 4, 11, 14)), (6, (8, 13, 22, 27))])
def test_initial_moves_and_immutable_flip(size, legal):
    game = Reversi(size)
    root = game.initial()
    assert game.legal_moves(root) == legal
    assert sum(root.cells) == 0
    assert len(game.features(root)) == 2 * size * size
    child = game.play(root, legal[0])
    assert child.turn == -1 and sum(child.cells) == 3
    assert sum(root.cells) == 0
    assert game.terminal_value(root) is None


def test_forced_pass_and_terminal_scoring():
    game = Reversi(4)
    state = ReversiState((0, 1, *([-1] * 14)))
    assert game.legal_moves(state) == (16,)
    assert game.terminal_value(state) is None
    passed = game.play(state, 16)
    assert game.legal_moves(passed) == (0,)
    finished = game.play(passed, 0)
    assert game.legal_moves(finished) == ()
    assert game.terminal_value(finished) == -1
    with pytest.raises(ValueError, match="pass"):
        game.play(game.initial(), 16)


@pytest.mark.parametrize("size", [4, 6])
def test_play_complete_games_with_reference_search(size):
    game = Reversi(size)
    model = ReversiHeuristic(game)
    root = game.initial()
    # Exercise a real legal tree, then complete it with deterministic random moves.
    result = search(game, model, root, SearchConfig((4, 2), 2))
    assert result.move in game.legal_moves(root)
    assert result.stats.frontier_slots == 8
    rng = random.Random(541)
    state = root
    for _ in range(2 * size * size):
        if game.terminal_value(state) is not None:
            break
        state = game.play(state, rng.choice(game.legal_moves(state)))
    else:
        pytest.fail("Reversi did not terminate within the placement/pass bound")
    assert game.terminal_value(state) == state.turn * sum(state.cells) / (size * size)


def test_search_handles_a_forced_pass_and_exact_loss():
    game = Reversi(4)
    root = ReversiState((0, 1, *([-1] * 14)))
    result = search(game, ReversiHeuristic(game), root, SearchConfig((4, 2), 3))
    assert result.move == game.pass_move
    assert result.root_scores == (-1.0,) * 4
    assert result.stats.value_requests == 0
