"""Compare one-shot and fixed-frontier agents against exact Reversi outcomes."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from mcnn_neural.builder import Network
from mcnn_neural.search import PipelineTiming, SearchConfig, estimate_runtime, search
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.search.reversi_oracle import (
    MAPS,
    BitReversi,
    BitState,
    ReversiOracle,
    transform,
)
from mcnn_neural.search.timing import folded_model_latency_gt

# Declared before test evaluation. Oversized frontiers are excluded, not given
# free storage beyond the model's natural feedback-loop slot count.
SETTINGS = [
    ((4,), 0),
    ((4, 2), 4),
    ((4, 2), 8),
    ((4, 4), 0),
    ((4, 4), 2),
    ((4, 4), 8),
    ((4, 2, 2), 2),
    ((4, 2, 2), 4),
    ((4, 2, 2), 8),
    ((4, 2), 0),
    ((4, 2), 2),
    ((4, 4), 4),
    ((4, 4, 2), 2),
    ((6, 4, 2), 4),
    ((8, 4, 2), 4),
    ((8, 3, 3), 4),
    ((8, 5, 2), 4),
    ((8, 4, 3), 4),
    ((8, 4, 4), 4),
    ((8, 6, 3), 4),
    ((8, 5, 4), 4),
    ((4, 2, 2, 2), 0),
    ((4, 2, 2, 2), 2),
    ((4, 3, 2, 2), 2),
    ((4, 4, 2, 2), 2),
    ((4, 4, 4, 2), 2),
    ((4, 4, 4, 2), 4),
]


def roots(path, split, limit, seed):
    with np.load(path) as data:
        indexes = [
            i
            for i in range(len(data["x"]))
            if data["split"][i] == split
            and (data["q"][i] != -127).sum() >= 2
            and data["empty"][i] >= 4
        ]
        rng = random.Random(seed)
        rng.shuffle(indexes)
        # Equalize phase representation instead of letting the largest phase dominate.
        groups = {}
        for i in indexes:
            groups.setdefault(int(data["empty"][i]), []).append(i)
        selected = []
        while groups and len(selected) < limit:
            for phase in sorted(groups, reverse=True):
                selected.append(groups[phase].pop())
                if not groups[phase]:
                    del groups[phase]
                if len(selected) == limit:
                    break
        states = []
        for i in selected:
            key = int(data["key"][i])
            mapping = rng.choice(MAPS)
            states.append(
                BitState(transform(key & 65535, mapping), transform(key >> 16, mapping))
            )
        return states


def choose(game, evaluator, state, config):
    if config is None:
        p = evaluator.evaluate([state])[0]
        return max(game.legal_moves(state), key=lambda move: (p.policy[move], -move))
    return search(game, evaluator, state, config).move


def decisions(game, evaluator, states, config, oracle):
    regrets = []
    wdl = []
    opt = []
    top_covered = []
    details = []
    for state in states:
        target = oracle.action_values(state.own, state.other)
        move = choose(game, evaluator, state, config)
        best = max(target.values())
        actual = target[move]
        regrets.append(best - actual)
        opt.append(best == actual)
        wdl.append(np.sign(best) == np.sign(actual))
        p = evaluator.evaluate([state])[0]
        ranked = sorted(target, key=lambda m: (-p.policy[m], m))
        b = 1 if config is None else config.branching[0]
        top_covered.append(any(target[m] == best for m in ranked[:b]))
        details.append(
            {
                "own": state.own,
                "other": state.other,
                "move": move,
                "best": best,
                "actual": actual,
            }
        )
    return {
        "positions": len(states),
        "optimal_move": float(np.mean(opt)),
        "preserves_wdl": float(np.mean(wdl)),
        "mean_disc_regret": float(np.mean(regrets)),
        "root_optimum_in_shortlist": float(np.mean(top_covered)),
        "error_examples": [d for d in details if d["actual"] < d["best"]][:5],
    }


def against_oracle(game, evaluator, openings, config, oracle):
    results = []
    expected = []
    margins = []
    win_conversion = []
    for initial in openings:
        initial_value = oracle.value(initial.own, initial.other)
        for agent_color in (1, -1):
            state = initial
            for _ in range(32):
                terminal = game.terminal_value(state)
                if terminal is not None:
                    margin = 16 * terminal * state.turn * agent_color
                    break
                if state.turn == agent_color:
                    move = choose(game, evaluator, state, config)
                else:
                    q = oracle.action_values(state.own, state.other)
                    move = max(q, key=lambda m: (q[m], -m))
                state = game.play(state, move)
            else:
                raise RuntimeError("game failed to terminate")
            margins.append(margin)
            result = 0.5 if margin == 0 else float(margin > 0)
            results.append(result)
            target = initial_value * agent_color
            expected.append(0.5 if target == 0 else float(target > 0))
            if target > 0:
                win_conversion.append(float(margin > 0))
    return {
        "games": len(results),
        "wins": sum(r == 1 for r in results),
        "draws": sum(r == 0.5 for r in results),
        "losses": sum(r == 0 for r in results),
        "score": float(np.mean(results)),
        "perfect_score": float(np.mean(expected)),
        "winning_starts": len(win_conversion),
        "converts_winning_starts": float(np.mean(win_conversion))
        if win_conversion
        else None,
        "mean_disc_margin": float(np.mean(margins)),
    }


def evaluate(args):
    game = BitReversi()
    oracle = ReversiOracle()
    states = roots(args.data, args.split, args.positions, 9281 + args.split)
    openings = states[: args.games]
    canonical_groups = len(states)
    if args.all_symmetries:
        states = [
            BitState(transform(state.own, mapping), transform(state.other, mapping))
            for state in states
            for mapping in MAPS
        ]
    report = {
        "split": "validation" if args.split == 1 else "test",
        "roots": len(states),
        "canonical_groups": canonical_groups,
        "symmetry_views": 8 if args.all_symmetries else 1,
        "minimum_empty_cells": 4,
        "all_roots_have_multiple_moves": True,
        "root_sampling": "Phase-balanced unique held-out canonical positions, independently rotated/reflected.",
        "controller_cost": "Model-core timing only; exact rules, policy ranking and feedback hardware are not designed.",
        "models": {},
    }
    selection = json.loads(args.selection.read_text()) if args.selection else None
    for folder in sorted(args.models.iterdir()):
        if not (folder / "network.json").exists():
            continue
        start = time.monotonic()
        graph = Network.load(folder / "network.json")
        evaluator = RawPolicyValue(graph, game.features, key=lambda s: (s.own, s.other))
        sizes = (graph.input.width, *(len(a.weights) for a in graph.modules[::2]))
        latency = folded_model_latency_gt(sizes, active_outputs=18)
        capacity = math.ceil(latency / 5)
        settings = [("one_shot", None)]
        if not args.one_shot_only:
            settings += [
                (
                    "b" + "_".join(map(str, b)) + "_r" + str(r),
                    SearchConfig(b, r, capacity),
                )
                for b, r in SETTINGS
                if math.prod(b) <= capacity
            ]
        records = {}
        for name, config in settings:
            record = decisions(game, evaluator, states, config, oracle)
            if config is None:
                record["runtime_seconds"] = (
                    folded_model_latency_gt(sizes, active_outputs=17) / 20
                )
                record["runtime"] = {"model_calls": 1}
            else:
                timing = estimate_runtime(config, PipelineTiming(latency))
                record["runtime_seconds"] = timing.total_seconds
                record["runtime"] = asdict(timing)
            play_games = args.games and (
                selection is None
                or name in selection.get(folder.name, {}).get("settings", [])
            )
            if play_games:
                record["vs_oracle"] = against_oracle(
                    game, evaluator, openings, config, oracle
                )
            records[name] = record
            print(
                folder.name,
                name,
                record["positions"],
                round(record["optimal_move"], 3),
                round(record["mean_disc_regret"], 3),
                round(record["runtime_seconds"], 2),
                flush=True,
            )
        report["models"][folder.name] = {
            "sizes": sizes,
            "latency_gt": latency,
            "capacity": capacity,
            "seconds": time.monotonic() - start,
            "settings": records,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).with_name("data.npz")
    )
    parser.add_argument(
        "--models", type=Path, default=Path(__file__).with_name("models")
    )
    parser.add_argument("--split", type=int, choices=[1, 2], default=1)
    parser.add_argument("--positions", type=int, default=128)
    parser.add_argument(
        "--games",
        type=int,
        default=0,
        help="Paired-color openings per setting; zero disables games",
    )
    parser.add_argument("--one-shot-only", action="store_true")
    parser.add_argument(
        "--all-symmetries",
        action="store_true",
        help="Evaluate every held-out root in all eight orientations; games still use unique openings",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Validation-selected settings for paired games; decision metrics still cover every declared setting",
    )
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
