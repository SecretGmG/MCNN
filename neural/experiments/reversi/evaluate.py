"""Compare direct policy and two fixed-frontier readouts on larger Reversi."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from mcnn_neural.search import PipelineTiming, SearchConfig, estimate_runtime, search
from mcnn_neural.search.policy_value import MaxQValue as QMax
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.search.reversi_bitboard import (
    BitReversi,
    Board,
    NativeTeacher,
    WinLossGame,
)
from mcnn_neural.search.timing import folded_model_latency_gt

SETTINGS = [((4, 2), 2), ((4, 2, 2), 2), ((8, 4, 2), 4), ((4, 2), 8)]


def choose(game, model, state, config):
    if config is None:
        prediction = model.evaluate([state])[0]
        return max(
            game.legal_moves(state), key=lambda move: (prediction.policy[move], -move)
        )
    raw = model.model if isinstance(model, QMax) else model
    if (
        getattr(raw, "graph", None) is not None
        and raw.graph.metadata.get("utility") == "wdl"
    ):
        game = WinLossGame(game)
    return search(game, model, state, config).move


def states_from(path, split, size, mid_count, end_count):
    game = BitReversi(size)
    rng = random.Random(783 + split)
    groups = {"midgame": [], "endgame": []}
    with np.load(path) as data:
        indexes = list(np.where(data["split"] == split)[0])
        rng.shuffle(indexes)
        for i in indexes:
            x = data["x"][i]
            state = Board(
                sum(int(b) << j for j, b in enumerate(x[: game.area])),
                sum(int(b) << j for j, b in enumerate(x[game.area :])),
            )
            if len(game.legal_moves(state)) < 2:
                continue
            empty = int(data["empty"][i])
            # Separate exact endgames from the harder midgame decision benchmark.
            bucket = (
                "endgame"
                if 4 <= empty <= 8
                else "midgame"
                if (10 <= empty <= 26 if size == 6 else 18 <= empty <= 50)
                else None
            )
            if bucket:
                groups[bucket].append(state)
    return {
        "midgame": groups["midgame"][:mid_count],
        "endgame": groups["endgame"][:end_count],
    }


def decisions(game, model, states, config, labels):
    regrets = []
    bestmoves = []
    wdl = []
    value_errors = []
    for s, q in zip(states, labels, strict=True):
        m = choose(game, model, s, config)
        best = max(q.values())
        regrets.append(best - q[m])
        bestmoves.append(abs(best - q[m]) < 1e-7)
        wdl.append(np.sign(best) == np.sign(q[m]))
        base = model.model if isinstance(model, QMax) else model
        wdl_utility = (
            getattr(base, "graph", None) is not None
            and base.graph.metadata.get("utility") == "wdl"
        )
        target = float(np.sign(best)) if wdl_utility else best
        factor = 1 if wdl_utility else game.area
        value_errors.append((factor * model.evaluate([s])[0].value - target) ** 2)
        base = model.model if isinstance(model, QMax) else model
        if hasattr(base, "cache"):
            base.cache.clear()
    return {
        "positions": len(states),
        "best_move_agreement": float(np.mean(bestmoves)),
        "mean_disc_regret": float(np.mean(regrets)),
        "preserves_estimated_wdl": float(np.mean(wdl)),
        ("value_rmse_wdl" if wdl_utility else "value_rmse_discs"): float(
            np.sqrt(np.mean(value_errors))
        ),
        "regrets": regrets,
    }


def game_results(game, model, starts, config, opponent):
    outcomes = []
    margins = []
    for initial in starts:
        for color in (1, -1):
            state = initial
            for _ in range(2 * game.area):
                terminal = game.terminal_value(state)
                if terminal is not None:
                    margin = terminal * game.area * state.turn * color
                    margins.append(margin)
                    outcomes.append(1 if margin > 0 else 0.5 if margin == 0 else 0)
                    break
                legal = game.legal_moves(state)
                if len(legal) == 1:
                    move = legal[0]
                elif state.turn == color:
                    move = choose(game, model, state, config)
                else:
                    q = opponent.q(state)
                    move = max(q, key=lambda m: (q[m], -m))
                state = game.play(state, move)
                base = model.model if isinstance(model, QMax) else model
                if hasattr(base, "cache"):
                    base.cache.clear()
            else:
                raise RuntimeError("Reversi game did not terminate")
    return {
        "games": len(outcomes),
        "wins": outcomes.count(1),
        "draws": outcomes.count(0.5),
        "losses": outcomes.count(0),
        "score": float(np.mean(outcomes)),
        "mean_disc_margin": float(np.mean(margins)),
        "outcomes": outcomes,
    }


def run(args):
    folder = args.folder or args.root / f"{args.size}x{args.size}"
    game = BitReversi(args.size)
    groups = states_from(
        folder / "data.npz", args.split, args.size, args.positions, args.endgames
    )
    teacher = NativeTeacher(
        game,
        depth=args.judge_depth,
        exact_empty=args.judge_exact,
        cached=args.cached_teacher,
    )
    label_path = folder / f"judge_{args.split}.json"
    digest = hashlib.sha256((folder / "data.npz").read_bytes()).hexdigest()
    identity = {
        "data_sha256": digest,
        "positions": args.positions,
        "endgames": args.endgames,
        "teacher_sha256": teacher.source_sha256,
        "teacher_depth": args.judge_depth,
        "exact_empty": args.judge_exact,
    }
    if (
        label_path.exists()
        and json.loads(label_path.read_text()).get("identity") == identity
    ):
        cached = json.loads(label_path.read_text())["labels"]
        labels = {
            k: [{int(m): v for m, v in q.items()} for q in rows]
            for k, rows in cached.items()
        }
    else:
        labels = {k: [teacher.q(s) for s in states] for k, states in groups.items()}
        label_path.write_text(
            json.dumps({"identity": identity, "labels": labels}, indent=2) + "\n"
        )
    selection = (
        json.loads((folder / "selection.json").read_text())
        if args.split == 2 or args.append
        else {}
    )
    report = {
        "size": args.size,
        "split": args.split,
        "teacher_depth": args.judge_depth,
        "exact_empty": args.judge_exact,
        "data_sha256": digest,
        "midgame": f"Approximate depth-{args.judge_depth} teacher agreement, not optimal-move accuracy.",
        "endgame": "Exact final occupied-disc margin on roots with four to eight empty cells.",
        "models": {},
    }
    if args.append and (folder / f"evaluation_{args.split}.json").exists():
        previous = json.loads((folder / f"evaluation_{args.split}.json").read_text())
        if (
            previous["data_sha256"] != digest
            or previous["teacher_depth"] != args.judge_depth
            or previous["exact_empty"] != args.judge_exact
        ):
            raise ValueError("cannot append different fixtures")
        report["models"] = previous["models"]
    report["baselines"] = {}
    for name, depth, exact in (("heuristic_depth1", 1, 0), ("teacher_depth4", 4, 8)):
        baseline = NativeTeacher(game, depth, exact)
        report["baselines"][name] = {
            bucket: decisions(game, baseline, states, None, labels[bucket])
            for bucket, states in groups.items()
        }
    paths = sorted((folder / "models").glob("*/network.json"))
    if args.models:
        paths = [p for p in paths if p.parent.name in args.models]
    if args.baseline:
        paths.append(args.baseline)
    if not paths:
        raise ValueError("no matching checkpoints")
    for path in paths:
        model = RawPolicyValue(path, game.features, key=lambda s: (s.own, s.other))
        name = (
            "previous128"
            if args.baseline is not None and path == args.baseline
            else path.parent.name
        )
        widths = (2 * game.area, *(len(a.weights) for a in model.graph.modules[::2]))
        latency = folded_model_latency_gt(
            widths, active_outputs=game.area + 2, binary_readout=False
        )
        timing = PipelineTiming(latency, 5)
        capacity = math.ceil(latency / 5)
        settings = {"one_shot": (model, None)}
        if args.split == 1:
            candidates = (
                [
                    ((2,), 0),
                    ((4,), 0),
                    ((8,), 0),
                    ((16,), 0),
                    ((4, 4), 0),
                    ((8, 4), 0),
                    ((8, 8), 0),
                    ((16, 4), 0),
                    ((4, 2), 0),
                    ((4, 2), 1),
                    ((4, 2), 2),
                    ((4, 2, 2), 0),
                    ((4, 2, 2), 2),
                ]
                if args.fast_search
                else SETTINGS
            )
            for branching, rollout in candidates:
                if math.prod(branching) > capacity:
                    continue
                key = "b" + "_".join(map(str, branching)) + f"_r{rollout}"
                for readout in ("value", "qmax"):
                    settings[f"{readout}_{key}"] = (
                        model if readout == "value" else QMax(game, model),
                        SearchConfig(branching, rollout, capacity),
                    )
        else:
            selected_keys = (
                json.loads(args.settings_file.read_text())[name]
                if args.settings_file
                else [selection[name][r] for r in ("value", "qmax")]
            )
            for key in selected_keys:
                if key == "one_shot":
                    continue
                readout = key.split("_", 1)[0]
                if readout not in ("value", "qmax"):
                    raise ValueError("invalid frozen readout")
                branch, rollout = key.split("_b")[1].split("_r")
                settings[key] = (
                    model if readout == "value" else QMax(game, model),
                    SearchConfig(
                        tuple(map(int, branch.split("_"))), int(rollout), capacity
                    ),
                )
        result = {
            "sizes": widths,
            "utility": model.graph.metadata.get("utility", "disc_margin"),
            "weight_shelves": sum(a * b for a, b in pairwise(widths)),
            "capacity": capacity,
            "settings": {},
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "checkpoint": str(path),
        }
        for key, (evaluator, config) in settings.items():
            record = {
                k: decisions(game, evaluator, states, config, labels[k])
                for k, states in groups.items()
            }
            record["runtime_seconds"] = (
                latency / 20
                if config is None
                else estimate_runtime(config, timing).total_seconds
            )
            if config is not None:
                record["timing"] = asdict(estimate_runtime(config, timing))
            if args.games:
                # Predefined shallow exploratory openings are independent of model choices.
                rng = random.Random(4192)
                starts = []
                if args.openings_file:
                    records = json.loads(args.openings_file.read_text())[
                        "validation" if args.split == 1 else "test"
                    ]
                    if args.games > len(records):
                        raise ValueError("not enough frozen openings")
                    for moves in records[: args.games]:
                        state = game.initial()
                        for move in moves:
                            state = game.play(state, move)
                        starts.append(state)
                else:
                    for _ in range(args.games):
                        state = game.initial()
                        for _ in range(4):
                            state = game.play(
                                state, rng.choice(game.legal_moves(state))
                            )
                        starts.append(state)
                record["games_vs_depth4"] = game_results(
                    game, evaluator, starts, config, NativeTeacher(game, 4, 8)
                )
            result["settings"][key] = record
            print(
                args.size,
                name,
                key,
                round(record["midgame"]["mean_disc_regret"], 2),
                round(record["endgame"]["mean_disc_regret"], 2),
                round(record["runtime_seconds"], 1),
                flush=True,
            )
        report["models"][name] = result
        if args.split == 1:
            selection[name] = {
                r: min(
                    (
                        k
                        for k in settings
                        if k.startswith(r + "_")
                        and result["settings"][k]["runtime_seconds"]
                        <= args.search_budget
                    ),
                    key=lambda k: (
                        (
                            1
                            - result["settings"][k]["midgame"][
                                "preserves_estimated_wdl"
                            ]
                        )
                        + 0.5
                        * (
                            1
                            - result["settings"][k]["endgame"][
                                "preserves_estimated_wdl"
                            ]
                        )
                        if result["utility"] == "wdl"
                        else result["settings"][k]["midgame"]["mean_disc_regret"]
                        + 0.5 * result["settings"][k]["endgame"]["mean_disc_regret"]
                    ),
                )
                for r in ("value", "qmax")
            }
        (folder / f"evaluation_{args.split}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    if args.split == 1:
        (folder / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=[6, 8], required=True)
    p.add_argument("--split", type=int, choices=[1, 2], required=True)
    p.add_argument("--positions", type=int, default=48)
    p.add_argument("--endgames", type=int, default=48)
    p.add_argument("--games", type=int, default=0)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--folder", type=Path)
    p.add_argument("--models", nargs="+")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--judge-depth", type=int, default=6)
    p.add_argument("--judge-exact", type=int, default=10)
    p.add_argument("--cached-teacher", action="store_true")
    p.add_argument("--fast-search", action="store_true")
    p.add_argument("--search-budget", type=float, default=float("inf"))
    p.add_argument("--openings-file", type=Path)
    p.add_argument("--settings-file", type=Path)
    p.add_argument("--append", action="store_true")
    args = p.parse_args()
    if min(args.positions, args.endgames) < 1 or args.games < 0:
        p.error("invalid sample counts")
    run(args)


if __name__ == "__main__":
    main()
