"""Choose a runtime/quality shortlist on validation, then freeze paired matches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import game_results
from mcnn_neural.search import SearchConfig
from mcnn_neural.search.policy_value import MaxQValue, RawPolicyValue
from mcnn_neural.search.reversi_bitboard import BitReversi, NativeTeacher

ROOT = Path(__file__).resolve().parent / "6x6"


def parse(key, capacity):
    if key == "one_shot":
        return None
    branch, rollout = key.split("_b")[1].split("_r")
    return SearchConfig(tuple(map(int, branch.split("_"))), int(rollout), capacity)


def shortlist(folder):
    report = json.loads((folder / "evaluation_1.json").read_text())
    candidates = []
    for name, model in report["models"].items():
        if name == "previous128":
            continue
        for setting, record in model["settings"].items():
            score = (
                record["midgame"]["mean_disc_regret"]
                + 0.5 * record["endgame"]["mean_disc_regret"]
            )
            candidates.append((score, record["runtime_seconds"], name, setting))
    selected = {}
    for label, eligible in (
        ("direct", [c for c in candidates if c[3] == "one_shot"]),
        ("fast", [c for c in candidates if c[3] != "one_shot" and c[1] <= 90]),
        ("quality", [c for c in candidates if c[3] != "one_shot" and c[1] <= 160]),
    ):
        chosen = []
        seen = set()
        for candidate in sorted(
            c for c in eligible if report["models"][c[2]].get("utility") != "wdl"
        ):
            if candidate[2] in seen:
                continue
            chosen.append(candidate)
            seen.add(candidate[2])
            if len(chosen) == (2 if label == "direct" else 3):
                break
        if label != "direct" and "linear" not in seen:
            chosen.append(min(c for c in eligible if c[2] == "linear"))
        wdl_candidates = [
            c for c in eligible if report["models"][c[2]].get("utility") == "wdl"
        ]
        if wdl_candidates:

            def outcome_objective(candidate):
                record = report["models"][candidate[2]]["settings"][candidate[3]]
                return (1 - record["midgame"]["preserves_estimated_wdl"]) + 0.5 * (
                    1 - record["endgame"]["preserves_estimated_wdl"]
                ), candidate[1]

            chosen.append(min(wdl_candidates, key=outcome_objective))
        for index, (score, seconds, name, setting) in enumerate(chosen):
            model = report["models"][name]
            alias = label if index == 0 else f"{label}_alt{index}"
            selected[alias] = {
                "model": name,
                "checkpoint": model["checkpoint"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "setting": setting,
                "seconds": seconds,
                "capacity": model["capacity"],
                "validation_objective": score,
            }
    previous = ROOT / "models/binary/network.json"
    for label, setting, seconds in (
        ("previous_direct", "one_shot", 35.25),
        ("previous_search", "qmax_b4_2_2_r2", 221.5),
    ):
        selected[label] = {
            "model": "previous128",
            "checkpoint": str(previous),
            "checkpoint_sha256": hashlib.sha256(previous.read_bytes()).hexdigest(),
            "setting": setting,
            "seconds": seconds,
            "capacity": 141,
        }
    (folder / "match_selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected, indent=2), flush=True)


def freeze(folder):
    candidates = json.loads((folder / "match_selection.json").read_text())
    games = json.loads((folder / "matches_validation.json").read_text())
    assert set(candidates) == set(games["agents"])
    final = {}
    for role in ("direct", "fast", "quality"):
        aliases = [
            label
            for label in candidates
            if label == role or label.startswith(role + "_alt")
        ]
        winner = min(
            aliases,
            key=lambda label: (
                -games["agents"][label]["matches"]["4"]["score"],
                candidates[label]["seconds"],
                -games["agents"][label]["matches"]["4"]["mean_disc_margin"],
            ),
        )
        final[role] = {
            **candidates[winner],
            "validation_alias": winner,
            "validation_game_score": games["agents"][winner]["matches"]["4"]["score"],
        }
    for role in ("previous_direct", "previous_search"):
        final[role] = candidates[role]
    (folder / "validation_candidates.json").write_text(
        json.dumps(candidates, indent=2) + "\n"
    )
    (folder / "match_selection.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))


def run(args):
    folder = args.folder
    if args.select:
        shortlist(folder)
    selected = json.loads((folder / "match_selection.json").read_text())
    game = BitReversi(6)
    openings = json.loads((folder / "openings.json").read_text())[args.split][
        : args.openings
    ]
    if len(openings) != args.openings:
        raise ValueError("not enough frozen openings")
    starts = []
    for moves in openings:
        state = game.initial()
        for move in moves:
            state = game.play(state, move)
        starts.append(state)
    report = {
        "split": args.split,
        "opening_pairs": len(starts),
        "opponent_depths": args.opponents,
        "agents": {},
    }
    previous_report_path = folder / f"matches_{args.split}.json"
    previous_report = (
        json.loads(previous_report_path.read_text())
        if args.reuse and previous_report_path.exists()
        else {}
    )
    if previous_report and (
        previous_report.get("opening_pairs") != len(starts)
        or previous_report.get("opponent_depths") != args.opponents
    ):
        raise ValueError("cached fixture differs")
    for label, config in selected.items():
        path = Path(config["checkpoint"])
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == config["checkpoint_sha256"]
        )
        old = previous_report.get("agents", {}).get(label)
        if (
            old
            and old["checkpoint_sha256"] == config["checkpoint_sha256"]
            and old["setting"] == config["setting"]
        ):
            report["agents"][label] = old
            print(args.split, label, "reusing unchanged validation fixture", flush=True)
            continue
        model = RawPolicyValue(path, game.features, key=lambda s: (s.own, s.other))
        evaluator = (
            MaxQValue(game, model) if config["setting"].startswith("qmax_") else model
        )
        search_config = parse(config["setting"], config["capacity"])
        result = {**config, "matches": {}}
        for depth in args.opponents:
            opponent = NativeTeacher(game, depth, 8, cached=True)
            result["matches"][str(depth)] = game_results(
                game, evaluator, starts, search_config, opponent
            )
            print(args.split, label, depth, result["matches"][str(depth)], flush=True)
        report["agents"][label] = result
        (folder / f"matches_{args.split}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    (folder / f"matches_{args.split}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if args.controls:
        report["controls"] = {}
        for depth in (4, 6):
            baseline = NativeTeacher(game, depth, 8, cached=True)
            report["controls"][str(depth)] = {
                str(opponent): game_results(
                    game,
                    baseline,
                    starts,
                    None,
                    NativeTeacher(game, opponent, 8, cached=True),
                )
                for opponent in args.opponents
            }
        (folder / f"matches_{args.split}.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT / "refinement")
    p.add_argument("--select", action="store_true")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--openings", type=int, default=16)
    p.add_argument("--opponents", type=int, nargs="+", default=[4])
    p.add_argument("--controls", action="store_true")
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if args.select and args.split != "validation":
        p.error("selection is validation-only")
    if args.reuse and args.split != "validation":
        p.error("reuse is only enabled for unchanged validation fixtures")
    if args.freeze:
        if args.split != "validation" or args.select:
            p.error("freeze only completed validation choices")
        freeze(args.folder)
    else:
        run(args)
