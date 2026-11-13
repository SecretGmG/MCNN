"""Build search, run paired tournaments, and create/evaluate tactical suites."""

import argparse
import json
from pathlib import Path

from .benchmark import round_robin
from .bots import build_search
from .suite import evaluate_suite, generate_suite

DEFAULT_BOTS = ["random", "tactical", "search:10000", "search:100000"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-search")
    tournament = sub.add_parser("round-robin")
    tournament.add_argument("--bots", nargs="+", default=DEFAULT_BOTS)
    tournament.add_argument("--pairs", type=int, default=100)
    tournament.add_argument("--seed", type=int, default=2026)
    tournament.add_argument(
        "--opening-plies", type=int, nargs="+", default=[0, 2, 4, 6, 8]
    )
    tournament.add_argument("--output", type=Path, required=True)
    suite = sub.add_parser("make-suite")
    suite.add_argument("--positions", type=int, default=200)
    suite.add_argument("--late-positions", type=int, default=12)
    suite.add_argument("--seed", type=int, default=2026)
    suite.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("evaluate-suite")
    evaluate.add_argument("suite", type=Path)
    evaluate.add_argument("--bots", nargs="+", default=DEFAULT_BOTS)
    evaluate.add_argument("--seed", type=int, default=2026)
    evaluate.add_argument("--output", type=Path, required=True)
    sub.add_parser("models")
    data = sub.add_parser("make-data")
    data.add_argument("--games", type=int, default=1000)
    data.add_argument("--teacher-budget", type=int, default=10000)
    data.add_argument("--seed", type=int, default=3105)
    data.add_argument("--output", type=Path, required=True)
    data.add_argument(
        "--exclude-suite",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts/tactical-suite.json",
    )
    train = sub.add_parser("train")
    train.add_argument("data", type=Path)
    train.add_argument("--models", nargs="+")
    train.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    train.add_argument("--steps", type=int, default=2000)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--threads", type=int, default=1)
    train.add_argument("--output", type=Path, required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument("summary", type=Path)
    comparison.add_argument("--pairs", type=int, default=20)
    comparison.add_argument("--seed", type=int, default=2026)
    comparison.add_argument(
        "--suite",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts/tactical-suite.json",
    )
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build-search":
        build_search()
    elif args.command == "round-robin":
        result = round_robin(
            args.bots, args.pairs, args.seed, args.opening_plies, args.output
        )
        for match in result["matchups"]:
            print(
                f"{match['a']} vs {match['b']}: {match['a_score']:.1%} ({match['a_wins']}/{match['draws']}/{match['a_losses']} W/D/L)"
            )
    elif args.command == "make-suite":
        result = generate_suite(
            args.output, args.positions, args.late_positions, args.seed
        )
        print(
            f"{len(result['positions'])} positions, {result['exact_cases']} exact late-game cases"
        )
    elif args.command == "models":
        from .models import REGISTRY, create

        print(
            json.dumps(
                [
                    {**vars(spec), "timing": create(name).timing()}
                    for name, (spec, _) in REGISTRY.items()
                ],
                indent=2,
            )
        )
    elif args.command == "make-data":
        from .learning_data import generate

        generate(
            args.output, args.games, args.seed, args.teacher_budget, args.exclude_suite
        )
    elif args.command == "train":
        from .training import TrainConfig, train_all

        train_all(
            args.data,
            args.output,
            args.models,
            args.seeds,
            TrainConfig(
                steps=args.steps, batch_size=args.batch_size, threads=args.threads
            ),
        )
    elif args.command == "compare":
        from .experiments import compare

        compare(args.summary, args.output, args.suite, args.pairs, args.seed)
    else:
        result = evaluate_suite(args.suite, args.bots, args.output, args.seed)
        print(
            json.dumps(
                [
                    {k: v for k, v in row.items() if k != "decisions"}
                    for row in result["results"]
                ],
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
