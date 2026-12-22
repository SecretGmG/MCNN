"""Freeze quality and runtime choices using validation, never test results."""

import json
from pathlib import Path


def select(root: Path):
    report = json.loads((root / "validation_search.json").read_text())
    selection = {}
    for name, model in report["models"].items():
        items = [
            (key, value)
            for key, value in model["settings"].items()
            if key != "one_shot"
        ]
        best = min(
            items,
            key=lambda kv: (
                kv[1]["mean_disc_regret"],
                -kv[1]["optimal_move"],
                kv[1]["runtime_seconds"],
            ),
        )[0]
        eligible = [
            (key, value) for key, value in items if value["optimal_move"] >= 0.95
        ]
        balanced = min(eligible or items, key=lambda kv: kv[1]["runtime_seconds"])[0]
        selection[name] = {
            "settings": list(dict.fromkeys(["one_shot", balanced, best])),
            "best_quality": best,
            "balanced": balanced,
        }
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


if __name__ == "__main__":
    select(Path(__file__).parent)
