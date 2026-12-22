"""Game-independent, fixed-branching minimax with top-one leaf continuations.

Evaluators must be deterministic. Values are from the player-to-move's
perspective. Games alternate players after every move, including passes.
Only the current frontier, scores and the original root are retained.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import Protocol, TypeVar

State = TypeVar("State")


class Game(Protocol[State]):
    def player(self, state: State) -> int:
        """Return +1 or -1 for the player to move."""
        ...

    def legal_moves(self, state: State) -> Sequence[int]:
        """Return legal nonnegative action indices, including forced pass."""
        ...

    def play(self, state: State, move: int) -> State:
        """Return a new state without mutating the parent."""
        ...

    def terminal_value(self, state: State) -> float | None:
        """Return an exact terminal value for the mover, otherwise None."""
        ...


@dataclass(frozen=True)
class Evaluation:
    policy: tuple[float, ...]  # Indexed by action; larger is better for the mover.
    value: float  # Same scale as Game.terminal_value().


class Evaluator(Protocol[State]):
    def evaluate(self, states: Sequence[State]) -> Sequence[Evaluation]:
        """Return one deterministic policy/value prediction per state."""
        ...


@dataclass(frozen=True)
class SearchConfig:
    branching: tuple[int, ...] = (4, 2)
    rollout_depth: int = 2
    queue_capacity: int | None = None

    def __post_init__(self):
        if not isinstance(self.branching, tuple) or not self.branching:
            raise ValueError("branching must be a nonempty tuple")
        if any(type(b) is not int or b < 1 for b in self.branching):
            raise ValueError("branching factors must be positive integers")
        if type(self.rollout_depth) is not int or self.rollout_depth < 0:
            raise ValueError("rollout_depth must be a nonnegative integer")
        if self.queue_capacity is not None and (
            type(self.queue_capacity) is not int
            or self.queue_capacity < self.frontier_slots
        ):
            raise ValueError(
                "queue_capacity must accommodate the entire fixed frontier"
            )

    @property
    def frontier_slots(self) -> int:
        return prod(self.branching)

    @property
    def capacity(self) -> int:
        return (
            self.frontier_slots if self.queue_capacity is None else self.queue_capacity
        )


@dataclass(frozen=True)
class SearchStats:
    fill_requests: tuple[int, ...]
    rollout_requests: tuple[int, ...]
    value_requests: int
    terminal_slots: int
    frontier_slots: int

    @property
    def model_requests(self) -> int:
        return (
            sum(self.fill_requests) + sum(self.rollout_requests) + self.value_requests
        )


@dataclass(frozen=True)
class SearchResult:
    move: int | None
    root_rank: int | None
    value: float
    root_scores: tuple[float, ...]  # Policy-rank order, not board-coordinate order.
    stats: SearchStats


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("policy, value and terminal scores must be finite")
    return float(value)


def _ranked(game, state, prediction):
    legal = tuple(game.legal_moves(state))
    if not legal:
        raise ValueError(
            "nonterminal state has no legal move; represent forced pass explicitly"
        )
    if len(set(legal)) != len(legal) or any(
        type(move) is not int or not 0 <= move < len(prediction.policy)
        for move in legal
    ):
        raise ValueError("legal actions must be distinct indices into the policy")
    return sorted(legal, key=lambda move: (-prediction.policy[move], move))


def _predictions(game, evaluator, states):
    active = [state for state in states if game.terminal_value(state) is None]
    predictions = list(evaluator.evaluate(active)) if active else []
    if len(predictions) != len(active):
        raise ValueError("evaluator returned the wrong number of predictions")
    for prediction in predictions:
        _finite(prediction.value)
        for score in prediction.policy:
            _finite(score)
    return iter(predictions), len(active)


def _play(game, state, move):
    child = game.play(state, move)
    if game.player(child) != -game.player(state):
        raise ValueError("search requires alternating players, including passes")
    return child


def search(
    game: Game[State],
    evaluator: Evaluator[State],
    root: State,
    config: SearchConfig | None = None,
) -> SearchResult:
    """Fill a fixed frontier, greedily advance it, then back up its scores.

    Short branches repeat their last ranked legal child. Terminal branches
    repeat the terminal state. Padding preserves minimax and fixed slot order.
    Actual model calls skip terminal states; the timing budget retains slots.
    """
    config = config or SearchConfig()
    root_player = game.player(root)
    if root_player not in (-1, 1):
        raise ValueError("players must be +1 and -1")
    terminal = game.terminal_value(root)
    if terminal is not None:
        return SearchResult(
            None, None, _finite(terminal), (), SearchStats((), (), 0, 1, 0)
        )

    frontier = deque([root])
    root_policy = ()
    fill_requests = []
    for depth, branching in enumerate(config.branching):
        predictions, requests = _predictions(game, evaluator, frontier)
        fill_requests.append(requests)
        # Consume parents as children are emitted: no ancestor tree is retained.
        children = deque()
        while frontier:
            parent = frontier.popleft()
            if game.terminal_value(parent) is not None:
                children.extend([parent] * branching)
                continue
            prediction = next(predictions)
            if depth == 0:
                root_policy = (
                    prediction.policy
                )  # Scores only; reconstruct the final move later.
            legal = _ranked(game, parent, prediction)
            for rank in range(branching):
                children.append(_play(game, parent, legal[min(rank, len(legal) - 1)]))
        frontier = children

    rollout_requests = []
    for _ in range(config.rollout_depth):
        predictions, requests = _predictions(game, evaluator, frontier)
        rollout_requests.append(requests)
        for _ in range(len(frontier)):
            state = frontier.popleft()
            if game.terminal_value(state) is None:
                prediction = next(predictions)
                state = _play(game, state, _ranked(game, state, prediction)[0])
            frontier.append(state)

    # Evaluate the board AFTER the last move; its preceding prediction is stale.
    predictions, value_requests = _predictions(game, evaluator, frontier)
    scores = []
    terminal_slots = 0
    while frontier:
        state = frontier.popleft()
        value = game.terminal_value(state)
        if value is None:
            value = next(predictions).value
        else:
            terminal_slots += 1
        scores.append(_finite(value) * (1 if game.player(state) == root_player else -1))

    # Slots are lexicographic paths: deepest choice varies fastest. Each group
    # reduces immediately; only scores survive, never parent boards or moves.
    for depth in range(len(config.branching) - 1, 0, -1):
        width = config.branching[depth]
        reduce = max if depth % 2 == 0 else min
        scores = [
            reduce(scores[start : start + width])
            for start in range(0, len(scores), width)
        ]
    best = max(range(len(scores)), key=scores.__getitem__)
    ranked_root = _ranked(game, root, Evaluation(root_policy, 0.0))
    move = ranked_root[min(best, len(ranked_root) - 1)]
    stats = SearchStats(
        tuple(fill_requests),
        tuple(rollout_requests),
        value_requests,
        terminal_slots,
        config.frontier_slots,
    )
    return SearchResult(move, best, scores[best], tuple(scores), stats)
