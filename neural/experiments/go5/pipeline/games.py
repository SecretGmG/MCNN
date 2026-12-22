"""Paired complete games; no score is invented for a move-limit truncation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import choose, parse_config
from mcnn_neural.search.go import Go, GoHeuristic, area_margin
from mcnn_neural.search.policy_value import RawPolicyValue
from teacher import Teacher, teacher_move


def play(
    game, evaluator, records, config, opponent, engine=None, visits=32, max_moves=120
):
    slots = []
    for index, record in enumerate(records):
        for color in (1, -1):
            slots.append(
                {
                    "root": index,
                    "color": color,
                    "state": game.replay(record["moves"]),
                    "moves": list(record["moves"]),
                    "additional": 0,
                    "decisions": 0,
                }
            )
    heuristic = GoHeuristic(game)
    while True:
        active = [
            slot
            for slot in slots
            if slot["state"].passes < 2 and slot["additional"] < max_moves
        ]
        if not active:
            break
        for slot in active:
            if slot["state"].turn != slot["color"]:
                continue
            legal = game.legal_moves(slot["state"])
            if len(legal) == 1:
                move = legal[0]
            else:
                move = choose(game, evaluator, slot["state"], config)
                slot["decisions"] += 1
            slot["state"] = game.play(slot["state"], move)
            slot["moves"].append(move)
            slot["additional"] += 1
        enemies = [
            slot
            for slot in slots
            if slot["state"].passes < 2
            and slot["additional"] < max_moves
            and slot["state"].turn != slot["color"]
        ]
        if opponent == "katago":
            responses = engine.run([slot["moves"] for slot in enemies], visits)
            moves = [
                teacher_move(reply, game.legal_moves(slot["state"]))
                for slot, reply in zip(enemies, responses, strict=True)
            ]
        else:
            predictions = heuristic.evaluate([slot["state"] for slot in enemies])
            moves = [
                max(
                    game.legal_moves(slot["state"]),
                    key=lambda m: (prediction.policy[m], -m),
                )
                for slot, prediction in zip(enemies, predictions, strict=True)
            ]
        for slot, move in zip(enemies, moves, strict=True):
            slot["state"] = game.play(slot["state"], move)
            slot["moves"].append(move)
            slot["additional"] += 1
    margins = []
    outcomes = []
    for slot in slots:
        if slot["state"].passes < 2:
            outcomes.append(None)
            continue
        margin = area_margin(slot["state"].black, slot["state"].white) * slot["color"]
        margins.append(margin)
        outcomes.append(1 if margin > 0 else 0.5 if margin == 0 else 0)
    wins = sum(x == 1 for x in outcomes)
    draws = sum(x == 0.5 for x in outcomes)
    losses = sum(x == 0 for x in outcomes)
    unfinished = sum(x is None for x in outcomes)
    return {
        "games": len(slots),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "unfinished": unfinished,
        "score_lower_bound": (wins + 0.5 * draws) / len(slots),
        "score_upper_bound": (wins + 0.5 * draws + unfinished) / len(slots),
        "mean_margin_completed": float(np.mean(margins)) if margins else None,
        "mean_agent_decisions": float(np.mean([s["decisions"] for s in slots])),
        "outcomes": outcomes,
        "max_additional_moves": max_moves,
    }


def run(args):
    root = Path(__file__).parent
    selection = json.loads((root / "selection.json").read_text())
    choices = json.loads((root / "validation_choices.json").read_text())
    records = json.loads((root / f"{args.split}_roots.json").read_text())
    # First take one root per source game, preserving chronological/game parity diversity.
    seen = set()
    unique = []
    for record in records:
        if record["game_id"] not in seen:
            seen.add(record["game_id"])
            unique.append(record)
    records = unique[: args.openings]
    report = {
        "opponent": args.opponent,
        "teacher_visits": args.visits if args.opponent == "katago" else None,
        "paired_openings": len(records),
        "split": args.split,
        "modes": args.modes,
        "models": {},
    }
    game = Go()

    def evaluate(engine=None):
        for name, model in choices["models"].items():
            evaluator = RawPolicyValue(
                root / "models" / name / "network.json",
                game.features,
                key=game.feature_key,
            )
            settings = list(
                dict.fromkeys(
                    "one_shot" if mode == "one_shot" else selection[name][mode]
                    for mode in args.modes
                )
            )
            report["models"][name] = {}
            for setting in settings:
                config = parse_config(setting, model["capacity"])
                result = play(
                    game,
                    evaluator,
                    records,
                    config,
                    args.opponent,
                    engine,
                    args.visits,
                    args.max_moves,
                )
                report["models"][name][setting] = result
                print(
                    args.opponent,
                    name,
                    setting,
                    "WDLU",
                    result["wins"],
                    result["draws"],
                    result["losses"],
                    result["unfinished"],
                    flush=True,
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")

    if args.opponent == "katago":
        with Teacher(log=root / f"{args.split}_match_teacher.log") as engine:
            evaluate(engine)
    else:
        evaluate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opponent", choices=["heuristic", "katago"], default="heuristic"
    )
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--openings", type=int, default=16)
    parser.add_argument("--visits", type=int, default=32)
    parser.add_argument("--max-moves", type=int, default=120)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["one_shot", "best_search", "near_full"],
        default=["one_shot", "best_search", "near_full"],
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.openings, args.visits, args.max_moves) < 1:
        parser.error("counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
