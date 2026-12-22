"""Paired one-shot/frontier comparison with independent post-move teacher scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from mcnn_neural.search import PipelineTiming, SearchConfig, estimate_runtime, search
from mcnn_neural.search.go import Go, GoHeuristic
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.search.timing import folded_model_latency_gt
from teacher import Teacher, teacher_move

SETTINGS = [
    ((4,), 0),
    ((4, 2), 0),
    ((4, 2), 2),
    ((4, 2), 4),
    ((4, 2, 2), 2),
    ((4, 2, 2), 4),
    ((4, 4, 2), 2),
    ((4, 4, 2), 4),
    ((8, 4), 2),
    ((8, 4, 2), 2),
    ((8, 4, 2), 4),
    ((8, 5, 2), 4),
    ((8, 4, 3), 4),
    ((8, 4, 4), 4),
    ((12, 6, 3), 4),
    ((4, 2, 2, 2), 2),
    ((4, 4, 2, 2), 2),
    ((8, 4, 2, 2), 2),
]


def choose(game, evaluator, state, config):
    legal = game.legal_moves(state)
    if config is None:
        prediction = evaluator.evaluate([state])[0]
        return max(legal, key=lambda move: (prediction.policy[move], -move))
    return search(game, evaluator, state, config).move


def parse_config(name, capacity):
    if name == "one_shot":
        return None
    branch, rollout = name[1:].split("_r")
    return SearchConfig(tuple(map(int, branch.split("_"))), int(rollout), capacity)


def collect_choices(root, split):
    game = Go()
    records = json.loads((root / f"{split}_roots.json").read_text())
    states = [game.replay(record["moves"]) for record in records]
    report = {"split": split, "root_count": len(records), "models": {}}
    for folder in sorted((root / "models").iterdir()):
        if not (folder / "network.json").exists():
            continue
        started = time.monotonic()
        evaluator = RawPolicyValue(
            folder / "network.json", game.features, key=game.feature_key
        )
        graph = evaluator.graph
        sizes = (graph.input.width, *(len(a.weights) for a in graph.modules[::2]))
        latency = folded_model_latency_gt(sizes, active_outputs=27)
        capacity = math.ceil(latency / 5)
        configs = [("one_shot", None)] + [
            ("b" + "_".join(map(str, b)) + "_r" + str(d), SearchConfig(b, d, capacity))
            for b, d in SETTINGS
            if math.prod(b) <= capacity
        ]
        settings = {}
        for name, config in configs:
            picked = [choose(game, evaluator, state, config) for state in states]
            if config is None:
                runtime = {
                    "total_seconds": folded_model_latency_gt(sizes, active_outputs=26)
                    / 20,
                    "planned_model_requests": 1,
                    "steady_utilization": None,
                }
            else:
                estimate = estimate_runtime(config, PipelineTiming(latency))
                runtime = asdict(estimate) | {"total_seconds": estimate.total_seconds}
            settings[name] = {"moves": picked, "runtime": runtime}
            print(
                split,
                folder.name,
                name,
                "seconds",
                round(runtime["total_seconds"], 2),
                flush=True,
            )
        predicted = evaluator.evaluate(states)
        report["models"][folder.name] = {
            "sizes": sizes,
            "latency_gt": latency,
            "capacity": capacity,
            "checkpoint_sha256": hashlib.sha256(
                (folder / "network.json").read_bytes()
            ).hexdigest(),
            "root_values": [25 * p.value for p in predicted],
            "root_policies": [p.policy for p in predicted],
            "settings": settings,
            "software_seconds": time.monotonic() - started,
        }
        (root / f"{split}_choices.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def bootstrap_gain(gain, groups):
    unique = sorted(set(groups))
    rows = [np.flatnonzero(np.asarray(groups) == g) for g in unique]
    rng = np.random.default_rng(1197)
    samples = []
    for _ in range(1500):
        ids = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        samples.append(float(np.mean(gain[ids])))
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def score_choices(root, split, choices):
    game = Go()
    records = json.loads((root / f"{split}_roots.json").read_text())
    states = [game.replay(record["moves"]) for record in records]
    visits = 64 if split == "validation" else 128
    root_path = root / f"{split}_teacher.json"
    child_path = root / f"{split}_child_values.json"
    digest = hashlib.sha256((root / f"{split}_roots.json").read_bytes()).hexdigest()
    cached = json.loads(child_path.read_text()) if child_path.exists() else {}
    if cached.get("root_sha256") != digest or cached.get("visits") != visits:
        cached = {}
    values = cached.get("values", {})
    heuristic = GoHeuristic(game)
    heuristic_moves = [choose(game, heuristic, s, None) for s in states]
    with Teacher(log=root / f"{split}_scoring_teacher.log") as engine:
        context_path = root / f"{split}_teacher_context.json"
        context = {"root_sha256": digest, "visits": visits}
        if (
            root_path.exists()
            and context_path.exists()
            and json.loads(context_path.read_text()) == context
        ):
            responses = json.loads(root_path.read_text())
        else:
            responses = engine.run([r["moves"] for r in records], visits)
            root_path.write_text(json.dumps(responses) + "\n")
            context_path.write_text(json.dumps(context, indent=2) + "\n")
        reference = [
            teacher_move(reply, game.legal_moves(state))
            for reply, state in zip(responses, states, strict=True)
        ]
        requested = []
        sites = []
        for i, state in enumerate(states):
            moves = {reference[i], heuristic_moves[i]}
            for model in choices["models"].values():
                moves.update(
                    setting["moves"][i] for setting in model["settings"].values()
                )
            for move in sorted(moves):
                key = f"{i}:{move}"
                if key in values:
                    continue
                child = game.play(state, move)
                terminal = game.terminal_value(child)
                if terminal is not None:
                    values[key] = -25 * terminal
                else:
                    sites.append(key)
                    requested.append([*records[i]["moves"], move])
        for start in range(0, len(requested), 16):
            scored = engine.run(requested[start : start + 16], visits)
            for key, response in zip(sites[start : start + 16], scored, strict=True):
                values[key] = -float(response["rootInfo"]["scoreLead"])
            child_path.write_text(
                json.dumps(
                    {"root_sha256": digest, "visits": visits, "values": values},
                    indent=2,
                )
                + "\n"
            )
            print(
                split,
                "teacher-scored children",
                min(start + 16, len(requested)),
                "/",
                len(requested),
                flush=True,
            )
    baseline = np.clip(
        np.asarray([values[f"{i}:{move}"] for i, move in enumerate(reference)]), -25, 25
    )

    def metrics(moves):
        scores = np.clip(
            np.asarray([values[f"{i}:{move}"] for i, move in enumerate(moves)]), -25, 25
        )
        loss = baseline - scores
        return {
            "teacher_top1_agreement": float(np.mean(np.asarray(moves) == reference)),
            "mean_estimated_point_loss": float(np.mean(loss)),
            "within_2_points_of_teacher": float(np.mean(loss <= 2)),
            "estimated_blunders_over_5_points": int((loss > 5).sum()),
            "point_losses": loss.tolist(),
        }

    report = {
        "split": split,
        "positions": len(records),
        "source_games": len({r["game_id"] for r in records}),
        "teacher_visits": visits,
        "teacher": "KataGo approximate analysis, not exact optimal play",
        "score_definition": "Teacher-selected root move and every agent-selected move are independently reanalyzed after the move at the same visit budget. Both values are bounded to the possible -25..25 raw-area range. Positive loss favors teacher; negative is retained.",
        "grouped_bootstrap_unit": "source game",
        "heuristic": metrics(heuristic_moves),
        "models": {},
    }
    groups = [r["game_id"] for r in records]
    for name, model in choices["models"].items():
        settings = {}
        for key, setting in model["settings"].items():
            entry = metrics(setting["moves"]) | {"runtime": setting["runtime"]}
            settings[key] = entry
        direct = np.asarray(settings["one_shot"]["point_losses"])
        for key, setting in settings.items():
            gain = direct - np.asarray(setting["point_losses"])
            setting["point_gain_vs_one_shot"] = float(gain.mean())
            setting["gain_bootstrap95"] = bootstrap_gain(gain, groups)
        if "root_policies" in model:
            for key, setting in settings.items():
                width = 1 if key == "one_shot" else int(key[1:].split("_")[0])
                covered = []
                for i, policy in enumerate(model["root_policies"]):
                    ranked = sorted(
                        game.legal_moves(states[i]),
                        key=lambda move: (-policy[move], move),
                    )
                    covered.append(reference[i] in ranked[:width])
                setting["teacher_choice_in_root_shortlist"] = float(np.mean(covered))
        root_error = np.asarray(model["root_values"]) - np.asarray(
            [np.clip(r["rootInfo"]["scoreLead"], -25, 25) for r in responses]
        )
        report["models"][name] = {
            "sizes": model["sizes"],
            "capacity": model["capacity"],
            "checkpoint_sha256": model["checkpoint_sha256"],
            "fresh_value_rmse_points": float(np.sqrt(np.mean(root_error**2))),
            "settings": settings,
        }
    (root / f"{split}_search.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def select(root):
    report = json.loads((root / "validation_search.json").read_text())
    selection = {}
    for name, model in report["models"].items():
        entries = model["settings"]
        best = min(
            entries,
            key=lambda k: (
                entries[k]["mean_estimated_point_loss"],
                entries[k]["runtime"]["total_seconds"],
            ),
        )
        searched = [key for key in entries if key != "one_shot"]
        best_search = min(
            searched,
            key=lambda k: (
                entries[k]["mean_estimated_point_loss"],
                entries[k]["runtime"]["total_seconds"],
            ),
        )
        threshold = entries[best]["mean_estimated_point_loss"] + 0.5
        efficient = min(
            (
                key
                for key in entries
                if entries[key]["mean_estimated_point_loss"] <= threshold
            ),
            key=lambda k: entries[k]["runtime"]["total_seconds"],
        )
        full = max(searched, key=lambda k: entries[k]["runtime"]["steady_utilization"])
        selection[name] = {
            "best": best,
            "best_search": best_search,
            "efficient": efficient,
            "near_full": full,
            "game_settings": list(dict.fromkeys(["one_shot", best_search, full])),
        }
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--reuse-choices", action="store_true")
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).parent
    choices = (
        json.loads((root / f"{args.split}_choices.json").read_text())
        if args.reuse_choices
        else collect_choices(root, args.split)
    )
    score_choices(root, args.split, choices)
    if args.select:
        if args.split != "validation":
            parser.error("settings must be selected using validation only")
        select(root)


if __name__ == "__main__":
    main()
