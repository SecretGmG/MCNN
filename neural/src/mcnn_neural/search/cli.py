"""Run the reference search and/or print its pipeline runtime budget."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..builder import Network
from .frontier import SearchConfig, search
from .go import Go, GoHeuristic
from .policy_value import MaxQValue, RawPolicyValue
from .reversi import Reversi, ReversiHeuristic
from .reversi_bitboard import WinLossGame
from .timing import PipelineTiming, estimate_runtime, folded_model_latency_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branching", nargs="+", type=int, default=[4, 2])
    parser.add_argument("--rollout-depth", type=int, default=2)
    parser.add_argument("--queue-capacity", type=int)
    latency = parser.add_mutually_exclusive_group()
    latency.add_argument("--latency-rt", type=int)
    latency.add_argument("--latency-gt", type=int)
    parser.add_argument("--interval-gt", type=int, default=5)
    parser.add_argument("--feedback-gt", type=int, default=0)
    parser.add_argument("--reduction-gt", type=int, default=0)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Trained raw policy/value checkpoint; infer model-core latency unless overridden",
    )
    parser.add_argument(
        "--leaf-value",
        choices=["value", "qmax"],
        default="value",
        help="Use the separate value head or explicitly calibrated max legal Q",
    )
    parser.add_argument("--game", choices=["reversi", "go"])
    parser.add_argument("--size", type=int, choices=[4, 5, 6, 8])
    args = parser.parse_args()
    graph = Network.load(args.checkpoint) if args.checkpoint else None
    is_go = args.game == "go" or (
        args.game is None
        and (
            args.size == 5 or graph is not None and graph.metadata.get("game") == "go5"
        )
    )
    if is_go:
        if args.size not in (None, 5):
            parser.error("the Go adapter currently supports 5x5 only")
        game, heuristic = Go(), GoHeuristic()
        game_name = "go_5"
    else:
        if args.size == 5:
            parser.error("Reversi requires an even size")
        game = Reversi(
            args.size or (graph.metadata.get("board_size", 4) if graph else 4)
        )
        heuristic = ReversiHeuristic(game)
        game_name = f"reversi_{game.size}"
    if graph is not None and graph.input.width != len(game.features(game.initial())):
        parser.error("checkpoint input width differs from the selected game's encoding")
    if graph is not None and graph.metadata.get("utility") == "wdl":
        game = WinLossGame(game)
    model = RawPolicyValue(graph, game.features) if graph is not None else heuristic
    if args.latency_gt is not None:
        latency_gt = args.latency_gt
    elif args.latency_rt is not None:
        latency_gt = 2 * args.latency_rt
    elif args.checkpoint:
        graph = model.graph
        widths = (graph.input.width, *(len(a.weights) for a in graph.modules[::2]))
        latency_gt = folded_model_latency_gt(
            widths, active_outputs=max(model.actions, model.value_index + 1)
        )
    else:
        parser.error("supply --latency-gt/--latency-rt, or a trained --checkpoint")
    try:
        config = SearchConfig(
            tuple(args.branching), args.rollout_depth, args.queue_capacity
        )
        timing = PipelineTiming(
            latency_gt,
            args.interval_gt,
            args.feedback_gt,
            args.reduction_gt,
        )
        estimate = estimate_runtime(config, timing)
    except ValueError as error:
        parser.error(str(error))
    report = {
        "leaf_value": args.leaf_value,
        "config": asdict(config),
        "pipeline": asdict(timing),
        "latency_source": "supplied"
        if args.latency_gt is not None or args.latency_rt is not None
        else "folded_model_core_estimate",
        "runtime": asdict(estimate)
        | {
            "total_rt": estimate.total_rt,
            "total_seconds": estimate.total_seconds,
            "positions_per_second": estimate.positions_per_second,
        },
    }
    if args.leaf_value == "qmax" and graph is None:
        parser.error("--leaf-value qmax requires a calibrated checkpoint")
    if not args.estimate_only:
        try:
            evaluator = MaxQValue(game, model) if args.leaf_value == "qmax" else model
        except ValueError as error:
            parser.error(str(error))
        result = search(game, evaluator, game.initial(), config)
        report["demo"] = {
            "game": game_name,
            "evaluator": "integer_checkpoint"
            if args.checkpoint
            else "untrained_heuristic",
            "actual_model_requests": result.stats.model_requests,
            "result": asdict(result),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
