"""Freeze and evaluate only the validation-selected 6x6 runtime/quality agents."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "6x6/refinement"


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    selected = json.loads((FOLDER / "match_selection.json").read_text())
    settings = {}
    for record in selected.values():
        path = Path(record["checkpoint"])
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == record["checkpoint_sha256"]
        )
        settings.setdefault(record["model"], [])
        if record["setting"] not in settings[record["model"]]:
            settings[record["model"]].append(record["setting"])
    settings_path = FOLDER / "test_settings.json"
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    plan = {
        "selection_sha256": hashlib.sha256(
            (FOLDER / "match_selection.json").read_bytes()
        ).hexdigest(),
        "data_sha256": hashlib.sha256((FOLDER / "data.npz").read_bytes()).hexdigest(),
        "midgame_positions": 192,
        "endgame_positions": 96,
        "opening_pairs": 32,
        "opponents": [4, 6],
        "settings": settings,
        "selection_basis": "Validation game score among latency-bounded, decision-screened candidates; test never selects settings.",
    }
    (FOLDER / "test_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    run(
        ROOT / "evaluate.py",
        "--size",
        "6",
        "--folder",
        FOLDER,
        "--split",
        "2",
        "--positions",
        "192",
        "--endgames",
        "96",
        "--judge-depth",
        "8",
        "--judge-exact",
        "8",
        "--cached-teacher",
        "--settings-file",
        settings_path,
        "--models",
        *[name for name in settings if name != "previous128"],
        "--baseline",
        ROOT / "6x6/models/binary/network.json",
    )
    run(
        ROOT / "refine_match.py",
        "--folder",
        FOLDER,
        "--split",
        "test",
        "--openings",
        "32",
        "--opponents",
        "4",
        "6",
        "--controls",
    )


if __name__ == "__main__":
    main()
