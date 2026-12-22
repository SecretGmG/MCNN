"""Summarize frozen candidates and add independent game baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from evaluate import against_oracle, decisions, roots
from mcnn_neural.search import SearchConfig
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.search.reversi import Reversi, ReversiHeuristic, ReversiState
from mcnn_neural.search.reversi_oracle import (
    MAPS,
    BitReversi,
    BitState,
    ReversiOracle,
    canonical,
    transform,
)


class ArrayHeuristic:
    def __init__(self):
        self.model = ReversiHeuristic(Reversi(4))

    def evaluate(self, states):
        arrays = [
            ReversiState(
                tuple(
                    state.turn
                    * (
                        int(bool(state.own & (1 << i)))
                        - int(bool(state.other & (1 << i)))
                    )
                    for i in range(16)
                ),
                state.turn,
            )
            for state in states
        ]
        return self.model.evaluate(arrays)


def config_from_name(name, capacity):
    if name == "one_shot":
        return None
    branching, rollout = name[1:].split("_r")
    return SearchConfig(tuple(map(int, branching.split("_"))), int(rollout), capacity)


def opening_states():
    game = BitReversi()
    frontier = [game.initial()]
    groups = {}
    for depth in range(5):
        if depth in (0, 2, 3, 4):
            groups[depth] = list(frontier)
        children = {}
        for state in frontier:
            for move in game.legal_moves(state):
                child = game.play(state, move)
                own, other = canonical(child.own, child.other)
                children[own, other] = BitState(own, other)
        frontier = [children[key] for key in sorted(children)]
    result = []
    while groups and len(result) < 64:
        for depth in sorted(groups):
            result.append(groups[depth].pop())
            if not groups[depth]:
                del groups[depth]
            if len(result) == 64:
                break
    return result


def report(root: Path):
    test = json.loads((root / "test_search.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    verified = json.loads((root / "verification.json").read_text())
    game = BitReversi()
    oracle = ReversiOracle()
    base = roots(root / "data.npz", 2, 10000, 9283)
    states = [
        BitState(transform(state.own, mapping), transform(state.other, mapping))
        for state in base
        for mapping in MAPS
    ]
    random_optimal = []
    random_regret = []
    for state in states:
        q = list(oracle.action_values(state.own, state.other).values())
        random_optimal.append(q.count(max(q)) / len(q))
        random_regret.append(max(q) - float(np.mean(q)))
    heuristic = ArrayHeuristic()
    baselines = {
        "uniform_random_expected": {
            "optimal_move": float(np.mean(random_optimal)),
            "mean_disc_regret": float(np.mean(random_regret)),
        },
        "handwritten_one_shot": decisions(game, heuristic, states, None, oracle),
        "handwritten_games": against_oracle(game, heuristic, base[:64], None, oracle),
    }
    early = opening_states()
    rows = []
    for name, model in test["models"].items():
        direct = model["settings"]["one_shot"]
        chosen = selection[name]["best_quality"]
        searched = model["settings"][chosen]
        evaluator = RawPolicyValue(
            root / "models" / name / "network.json",
            game.features,
            key=lambda state: (state.own, state.other),
        )
        initial = {}
        early_results = {}
        for setting in selection[name]["settings"]:
            config = config_from_name(setting, model["capacity"])
            initial[setting] = against_oracle(
                game, evaluator, [game.initial()], config, oracle
            )
            early_results[setting] = against_oracle(
                game, evaluator, early, config, oracle
            )
        rows.append(
            {
                "model": name,
                "sizes": model["sizes"],
                "weight_shelves": verified[name]["dense_weight_shelves"],
                "one_shot_optimal": direct["optimal_move"],
                "one_shot_seconds": direct["runtime_seconds"],
                "search_setting": chosen,
                "search_optimal": searched["optimal_move"],
                "search_preserves_wdl": searched["preserves_wdl"],
                "search_seconds": searched["runtime_seconds"],
                "vs_oracle": searched["vs_oracle"],
                "initial_vs_oracle": initial,
                "early_opening_vs_oracle": early_results,
            }
        )
    summary = {
        "test_groups": len(base),
        "symmetry_views": 8,
        "decisions": len(states),
        "timing": "Conditional model-core schedule estimates at 20 TPS / 5 GT initiation; controller, move selection, state transport and rule-application hardware are excluded.",
        "selection": "Best-quality settings were frozen using validation disc regret before test evaluation. The all-symmetry test is a robustness audit with those choices unchanged.",
        "fast_experimental": {
            "model": "linear",
            "search": selection["linear"]["best_quality"],
            "limitation": "Loses the White initial-position game against the exact solver; not a solved bot.",
        },
        "recommended_neural": {
            "model": "binary64",
            "search": selection["binary64"]["best_quality"],
            "shorter_underfilled_variant": selection["binary64"]["balanced"],
        },
        "early_opening_suite": {
            "canonical_positions": len(early),
            "scope": "Deployment smoke test of initial and 2-4 ply openings; mixes data splits, not held-out generalization. No training or search settings changed.",
        },
        "models": rows,
        "baselines": baselines,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in rows:
        print(
            row["model"],
            row["one_shot_optimal"],
            row["search_optimal"],
            row["search_seconds"],
            flush=True,
        )
    print("baselines", json.dumps(baselines), flush=True)


if __name__ == "__main__":
    report(Path(__file__).parent)
