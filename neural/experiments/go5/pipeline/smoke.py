"""Deployment smoke games from the empty board and a tactical-player reference."""

import json
from pathlib import Path

from evaluate import parse_config
from games import play
from mcnn_neural.search.go import Go, GoHeuristic
from mcnn_neural.search.policy_value import RawPolicyValue
from teacher import Teacher


def run(root):
    game = Go()
    selection = json.loads((root / "selection.json").read_text())
    choices = json.loads((root / "validation_choices.json").read_text())
    records = json.loads((root / "test_roots.json").read_text())
    selected = []
    seen = set()
    for record in records:
        if record["game_id"] not in seen:
            seen.add(record["game_id"])
            selected.append(record)
        if len(selected) == 8:
            break
    report = {
        "teacher_visits": 32,
        "initial_position": "Empty board, komi 0, both agent colors; deployment smoke, not held-out generalization.",
        "models": {},
    }
    with Teacher(log=root / "smoke_teacher.log") as engine:
        heuristic = GoHeuristic(game)
        report["heuristic_baseline"] = play(
            game, heuristic, selected, None, "katago", engine, 32, 120
        )
        for name, model in choices["models"].items():
            evaluator = RawPolicyValue(
                root / "models" / name / "network.json",
                game.features,
                key=game.feature_key,
            )
            report["models"][name] = {}
            for setting in dict.fromkeys(["one_shot", selection[name]["best_search"]]):
                config = parse_config(setting, model["capacity"])
                result = play(
                    game, evaluator, [{"moves": []}], config, "katago", engine, 32, 120
                )
                report["models"][name][setting] = result
                print("initial", name, setting, result["outcomes"], flush=True)
                (root / "initial_games.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
    print("heuristic reference", report["heuristic_baseline"], flush=True)


if __name__ == "__main__":
    run(Path(__file__).parent)
