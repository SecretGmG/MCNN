"""Play fixed-White policies against the same 5×5 openings and opponents."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from collect import analysis
from game import BLACK, PASS, WHITE, Policy, move_index, starts, tactical_scores


def select_network(network, boards, legal):
    return [
        max(moves, key=lambda p: scores[p])
        for scores, moves in zip(network.scores(boards), legal, strict=True)
    ]


def tactical(boards, legal, randoms):
    return [
        int(tactical_scores(board, moves, rng).argmax())
        for board, moves, rng in zip(boards, legal, randoms, strict=True)
    ]


def random_moves(boards, legal, randoms):
    return [
        rng.choice([m for m in moves if m != PASS] or moves)
        for moves, rng in zip(legal, randoms, strict=True)
    ]


def tactical_reply(boards, legal, randoms):
    """A near-term tactical opponent with a one-move reply adjustment."""
    moves = []
    for board, available, rng in zip(boards, legal, randoms, strict=True):
        initial = tactical_scores(board, available, rng)
        best = sorted(available, key=lambda p: -initial[p])[:6]
        adjusted = []
        for move in best:
            after = board.clone()
            after.play(move)
            if after.consecutive_passes == 2:
                outcome = board.turn * after.raw_area_margin()
                adjusted.append(
                    initial[move] + (6 if outcome > 0 else -3 if outcome < 0 else 0)
                )
                continue
            reply = after.legal_moves()
            danger = max((after.candidate(p)[1] for p in reply if p != PASS), default=0)
            adjusted.append(initial[move] - 1.55 * danger)
        moves.append(best[int(np.argmax(adjusted))])
    return moves


def play(white, black, openings, seed, max_plies):
    boards = [b.clone() for b in openings]
    randoms = [random.Random(seed + i) for i in range(len(boards))]
    for _ in range(max_plies):
        active = [(i, b.turn) for i, b in enumerate(boards) if b.consecutive_passes < 2]
        if not active:
            break
        for color, choose in ((BLACK, black), (WHITE, white)):
            inds = [i for i, turn in active if turn == color]
            group = [boards[i] for i in inds]
            if not group:
                continue
            options = [board.legal_moves() for board in group]
            picked = choose(group, options, [randoms[i] for i in inds])
            for b, m in zip(group, picked, strict=True):
                b.play(m)
    finished = [board for board in boards if board.consecutive_passes == 2]
    record = [
        -b.raw_area_margin() if b.consecutive_passes == 2 else None for b in boards
    ]
    margins = [m for m in record if m is not None]
    return dict(
        games=len(boards),
        complete=len(finished),
        capped=len(boards) - len(finished),
        wins=sum(m > 0 for m in margins),
        draws=sum(m == 0 for m in margins),
        losses=sum(m < 0 for m in margins),
        mean_margin=float(np.mean(margins)) if margins else None,
        mean_plies=float(np.mean([len(b.history) for b in boards])),
        game_margins=record,
    )


def tournament(args, engine=None):
    openings = list(starts(args.openings, args.seed))
    opponents = {"tactical": tactical, "reply": tactical_reply, "random": random_moves}
    if engine:

        def teacher(boards, legal, randoms):
            results = engine.run(boards, args.visits, details=False)
            return [
                next(
                    (
                        m
                        for m in (move_index(x["move"]) for x in result["moveInfos"])
                        if m in moves
                    ),
                    PASS,
                )
                for moves, result in zip(legal, results, strict=True)
            ]

        opponents["teacher"] = teacher
    if set(args.opponents) - opponents.keys():
        raise ValueError("selected opponents are unavailable")
    players = {"tactical": tactical} if args.baseline else {}
    if args.teacher_white:
        players["teacher_white"] = teacher
    for ckpt in args.checkpoints:
        model = Policy(ckpt, readout=args.readout)
        players[ckpt.parent.name] = lambda boards, legal, _, net=model: select_network(
            net, boards, legal
        )
    results = {}
    for name, policy in players.items():
        results[name] = {}
        for opponent in args.opponents:
            scores = play(
                policy, opponents[opponent], openings, args.seed + 117, args.max_plies
            )
            results[name][opponent] = scores
            print(
                name,
                opponent,
                {k: v for k, v in scores.items() if k != "game_margins"},
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(opening_seed=args.seed, readout=args.readout, results=results),
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--openings", type=int, default=96)
    p.add_argument("--seed", type=int, default=95117)
    p.add_argument(
        "--readout", choices=("auto", "hex", "raw", "normalized"), default="auto"
    )
    p.add_argument("--max-plies", type=int, default=160)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--teacher-white", action="store_true")
    p.add_argument(
        "--opponents",
        nargs="+",
        choices=("random", "tactical", "reply", "teacher"),
        default=("tactical", "reply"),
    )
    p.add_argument("--katago", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("katago.cfg")
    )
    p.add_argument("--home-data", type=Path)
    p.add_argument("--visits", type=int, default=24)
    args = p.parse_args()
    if "teacher" in args.opponents or args.teacher_white:
        if not args.katago or not args.model:
            p.error("teacher games need --katago and --model")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with analysis(args, args.output.with_suffix(".katago.log")) as engine:
            tournament(args, engine)
    else:
        tournament(args)


if __name__ == "__main__":
    main()
