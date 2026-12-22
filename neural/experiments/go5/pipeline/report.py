"""Summarize frozen Go experiments without selecting or retraining models."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_text())


def main():
    test = load("test_search.json")
    selected = load("selection.json")
    games = {name: load(f"test_games_{name}.json") for name in ("heuristic", "katago")}
    summary = {
        "conclusion": "No consistent benefit from fixed-frontier search; models are not strong Go bots.",
        "timing_scope": "Conditional model-core seconds at 20 TPS; excludes rules, history, ranking, controller and feedback transport.",
        "training_rows": load("verification.json")["training_rows"],
        "test_positions": test["positions"],
        "teacher": test["teacher"],
        "models": {},
        "initial_position_smoke": load("initial_games.json"),
    }
    for name, model in test["models"].items():
        result = {
            "sizes": model["sizes"],
            "capacity": model["capacity"],
            "value_rmse_points": model["fresh_value_rmse_points"],
            "checkpoint_sha256": model["checkpoint_sha256"],
            "modes": {},
        }
        for mode in dict.fromkeys(
            ("one_shot", selected[name]["best_search"], selected[name]["near_full"])
        ):
            metrics = model["settings"][mode]
            result["modes"][mode] = {
                key: metrics[key]
                for key in (
                    "mean_estimated_point_loss",
                    "within_2_points_of_teacher",
                    "point_gain_vs_one_shot",
                    "gain_bootstrap95",
                )
            }
            result["modes"][mode]["seconds"] = metrics["runtime"]["total_seconds"]
            for opponent, record in games.items():
                game = record["models"][name].get(mode)
                if game is not None:
                    result["modes"][mode][opponent] = {
                        key: game[key]
                        for key in (
                            "games",
                            "wins",
                            "draws",
                            "losses",
                            "unfinished",
                            "score_lower_bound",
                        )
                    }
        summary["models"][name] = result
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
