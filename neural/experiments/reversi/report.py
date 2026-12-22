"""Produce a compact comparison from frozen larger-board measurements."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    summary = {
        "status": "Exploratory pilots; no strong-play claim or complete Minecraft controller.",
        "timing": "Conditional model-core estimates at 20 TPS and 5 GT initiation; excludes rules, ranking, board transport and feedback.",
        "boards": {},
    }
    for size in (6, 8):
        folder = ROOT / f"{size}x{size}"
        data = json.loads((folder / "data.json").read_text())
        test = json.loads((folder / "evaluation_2.json").read_text())
        board = {"data": data, "models": {}, "baselines": test["baselines"]}
        for name, model in test["models"].items():
            modes = {}
            for key, record in model["settings"].items():
                modes[key] = {
                    k: record[k] for k in ("runtime_seconds", "games_vs_depth4")
                }
                for bucket in ("midgame", "endgame"):
                    modes[key][bucket] = {
                        k: v for k, v in record[bucket].items() if k != "regrets"
                    }
            board["models"][name] = {
                "sizes": model["sizes"],
                "weight_shelves": model["weight_shelves"],
                "capacity": model["capacity"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "modes": modes,
            }
        summary["boards"][str(size)] = board
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def refinement(folder):
    import numpy as np

    matches = json.loads((folder / "matches_test.json").read_text())
    decisions = json.loads((folder / "evaluation_2.json").read_text())
    selected = json.loads((folder / "match_selection.json").read_text())
    summary = {
        "conclusion": "Same observed pooled game score with 30% lower core search time and half the weight shelves; no demonstrated strength increase.",
        "timing_scope": "Conditional model-core service estimate at 20 TPS and 5 GT initiation; excludes game rules, ranking, board transport and feedback circuitry.",
        "opening_pairs": matches["opening_pairs"],
        "opponents": matches["opponent_depths"],
        "data": json.loads((folder / "data.json").read_text()),
        "agents": {},
        "controls": matches["controls"],
        "bootstrap_unit": "One initial opening, keeping both colors and both opponents together.",
    }
    for name, record in matches["agents"].items():
        model = decisions["models"][record["model"]]
        metrics = model["settings"][record["setting"]]
        compact = {
            k: record[k]
            for k in ("model", "checkpoint", "checkpoint_sha256", "setting", "seconds")
        }
        compact.update(
            sizes=model["sizes"],
            weight_shelves=model["weight_shelves"],
            pooled_score=float(
                np.mean([r["score"] for r in record["matches"].values()])
            ),
            mean_disc_margin=float(
                np.mean([r["mean_disc_margin"] for r in record["matches"].values()])
            ),
            matches={
                op: {k: v for k, v in r.items() if k != "outcomes"}
                for op, r in record["matches"].items()
            },
        )
        for bucket in ("midgame", "endgame"):
            compact[bucket] = {
                k: v for k, v in metrics[bucket].items() if k != "regrets"
            }
        if name in ("direct", "fast", "quality"):
            reference = matches["agents"][
                "previous_direct" if name == "direct" else "previous_search"
            ]
            delta = np.mean(
                [
                    np.asarray(record["matches"][str(op)]["outcomes"])
                    - np.asarray(reference["matches"][str(op)]["outcomes"])
                    for op in matches["opponent_depths"]
                ],
                axis=0,
            )
            pairs = delta.reshape(-1, 2).mean(1)
            rng = np.random.default_rng(5081)
            bootstrap = pairs[rng.integers(len(pairs), size=(10000, len(pairs)))].mean(
                1
            )
            compact["paired_score_gain"] = float(pairs.mean())
            compact["paired_gain_bootstrap95"] = np.quantile(
                bootstrap, [0.025, 0.975]
            ).tolist()
            compact["runtime_reduction"] = 1 - record["seconds"] / reference["seconds"]
        summary["agents"][name] = compact
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    recommendation = {
        "primary": selected["quality"],
        "fast_tradeoff": selected["fast"],
        "strength_claim": "Same pooled observed score as previous search; equivalence/strength increase is not established by this sample.",
        "core_timing_only": True,
    }
    (folder / "recommendation.json").write_text(
        json.dumps(recommendation, indent=2) + "\n"
    )
    for name, record in summary["agents"].items():
        print(
            name,
            record["seconds"],
            record["pooled_score"],
            record.get("paired_gain_bootstrap95"),
        )


def initial_smoke(folder):
    from evaluate import game_results
    from mcnn_neural.search.policy_value import MaxQValue, RawPolicyValue
    from mcnn_neural.search.reversi_bitboard import BitReversi, NativeTeacher
    from refine_match import parse

    selected = json.loads((folder / "match_selection.json").read_text())
    game = BitReversi(6)
    result = {
        "scope": "Post-primary-test deployment diagnostic from the ordinary initial board. No agent selection or tuning follows these results.",
        "agents": {},
    }
    for name, record in selected.items():
        model = RawPolicyValue(
            Path(record["checkpoint"]), game.features, key=lambda s: (s.own, s.other)
        )
        evaluator = (
            MaxQValue(game, model) if record["setting"].startswith("qmax_") else model
        )
        config = parse(record["setting"], record["capacity"])
        result["agents"][name] = {
            str(depth): game_results(
                game,
                evaluator,
                [game.initial()],
                config,
                NativeTeacher(game, depth, 8, cached=True),
            )
            for depth in (4, 6)
        }
    (folder / "initial_smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    for name in ("summary.json", "recommendation.json"):
        path = folder / name
        report = json.loads(path.read_text())
        report["initial_position_diagnostic"] = result
        report["deployment_status"] = "Research candidate; assess initial-position diagnostic before deployment."
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "initial smoke",
        {
            name: {d: (r["wins"], r["draws"], r["losses"]) for d, r in rows.items()}
            for name, rows in result["agents"].items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.refinement:
        refinement(args.refinement)
        if args.smoke:
            initial_smoke(args.refinement)
    else:
        main()
