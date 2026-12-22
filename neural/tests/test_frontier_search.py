"""Check selective minimax, rollouts and fixed-slot bookkeeping independently."""

import pytest
from mcnn_neural.search import Evaluation, SearchConfig, search


class TreeGame:
    def player(self, state):
        return (-1) ** len(state)

    def legal_moves(self, state):
        return (0, 1) if len(state) < 4 else ()

    def play(self, state, move):
        assert move in self.legal_moves(state)
        return (*state, move)

    def terminal_value(self, state):
        return self.player(state) * sum(state) if len(state) == 4 else None


class TreeEvaluator:
    def __init__(self, game, values=None):
        self.game = game
        self.values = values or {}
        self.batches = []

    def evaluate(self, states):
        self.batches.append(len(states))
        return [
            Evaluation(
                (2.0, 1.0), self.game.player(state) * self.values.get(state, 0.0)
            )
            for state in states
        ]


def test_minimax_does_not_choose_the_most_optimistic_reply():
    game = TreeGame()
    model = TreeEvaluator(game, {(0, 0): 9, (0, 1): 1, (1, 0): 3, (1, 1): 4})
    result = search(game, model, (), SearchConfig((2, 2), 0))
    assert result.root_scores == (1, 3)
    assert result.move == 1 and result.value == 3
    assert result.stats.fill_requests == (1, 2)
    assert result.stats.value_requests == 4
    assert model.batches == [1, 2, 4]  # Root move recovery requires no extra inference.


def test_rollout_uses_top_one_and_evaluates_after_the_last_move():
    game = TreeGame()
    values = {
        (0, 0): 9,
        (0, 1): 1,
        (1, 0): 3,
        (1, 1): 4,
        (0, 0, 0): 5,
        (0, 1, 0): 6,
        (1, 0, 0): -1,
        (1, 1, 0): 2,
    }
    model = TreeEvaluator(game, values)
    result = search(game, model, (), SearchConfig((2, 2), 1))
    assert result.root_scores == (5, -1)  # Includes odd-depth perspective conversion.
    assert result.move == 0
    assert result.stats.rollout_requests == (4,)
    assert model.batches == [1, 2, 4, 4]


def test_padding_does_not_change_minimax():
    game = TreeGame()
    values = {(0, 0): 9, (0, 1): 1, (1, 0): 3, (1, 1): 4}
    padded = search(game, TreeEvaluator(game, values), (), SearchConfig((4, 3), 0))
    assert padded.root_scores == (1, 3, 3, 3)
    assert padded.move == 1  # Deterministic first-rank tie break.
    assert padded.stats.frontier_slots == 12


def test_terminals_are_absorbing_and_do_not_call_the_model():
    game = TreeGame()
    model = TreeEvaluator(game)
    result = search(game, model, (), SearchConfig((2, 2, 2), 5))
    assert result.stats.rollout_requests == (8, 0, 0, 0, 0)
    assert result.stats.value_requests == 0
    assert result.stats.terminal_slots == 8
    terminal = search(game, model, (0, 0, 1, 1), SearchConfig())
    assert terminal.move is None and terminal.value == 2
    assert terminal.stats.model_requests == 0


def recursive_reference(game, model, state, branching, rollout, root_player):
    terminal = game.terminal_value(state)
    if terminal is not None:
        return terminal * (1 if game.player(state) == root_player else -1)
    prediction = model.evaluate([state])[0]
    legal = sorted(game.legal_moves(state), key=lambda m: (-prediction.policy[m], m))
    if branching:
        scores = [
            recursive_reference(
                game, model, game.play(state, move), branching[1:], rollout, root_player
            )
            for move in legal[: branching[0]]
        ]
        return (max if game.player(state) == root_player else min)(scores)
    if rollout:
        return recursive_reference(
            game, model, game.play(state, legal[0]), (), rollout - 1, root_player
        )
    return prediction.value * (1 if game.player(state) == root_player else -1)


@pytest.mark.parametrize("branching", [(1,), (2,), (2, 2), (3, 3, 2), (2, 2, 2, 2, 2)])
@pytest.mark.parametrize("rollout", [0, 1, 2, 5])
def test_matches_independent_recursive_reference(branching, rollout):
    game = TreeGame()

    class Model:
        def evaluate(self, states):
            return [
                Evaluation(
                    (float(len(s) % 2), 1.0),
                    game.player(s) * (sum((i + 1) * m for i, m in enumerate(s)) - 2),
                )
                for s in states
            ]

    result = search(game, Model(), (), SearchConfig(branching, rollout))
    assert result.value == recursive_reference(game, Model(), (), branching, rollout, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"branching": ()},
        {"branching": (True,)},
        {"branching": (0,)},
        {"branching": (2, 2), "queue_capacity": 3},
        {"rollout_depth": -1},
        {"queue_capacity": True},
        {"rollout_depth": 1.5},
    ],
)
def test_invalid_search_config(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)


def test_rejects_bad_evaluator_results():
    game = TreeGame()

    class WrongLength:
        def evaluate(self, states):
            return []

    with pytest.raises(ValueError, match="number of predictions"):
        search(game, WrongLength(), ())

    class Nonfinite:
        def evaluate(self, states):
            return [Evaluation((float("nan"), 1.0), 0.0) for _ in states]

    with pytest.raises(ValueError, match="finite"):
        search(game, Nonfinite(), ())


def test_search_from_the_other_players_turn():
    game = TreeGame()
    model = TreeEvaluator(
        game, {(0, 0, 0): 3, (0, 0, 1): -2, (0, 1, 0): 1, (0, 1, 1): 4}
    )
    config = SearchConfig((2, 2), 0)
    root = (0,)
    result = search(game, model, root, config)
    assert result.value == recursive_reference(
        game, TreeEvaluator(game, model.values), root, config.branching, 0, -1
    )
