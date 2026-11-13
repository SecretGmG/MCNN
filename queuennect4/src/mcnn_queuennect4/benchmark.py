"""Paired-colour round robins, full replay logs and per-opening uncertainty."""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from pathlib import Path

from .bots import make_bot
from .game import Board


def opening(seed: int, plies: int) -> list[int]:
    if not 0 <= plies <= 40:
        raise ValueError("opening plies must be in [0, 40]")
    rng = random.Random(seed)
    for _ in range(1000):
        board, moves = Board(), []
        for _ in range(plies):
            if board.outcome is not None:
                break
            move = rng.choice(board.legal_moves())
            board = board.play(move)
            moves.append(move)
        if len(moves) == plies and board.outcome is None:
            return moves
    raise ValueError("unable to sample a nonterminal opening")


def replay(moves: list[int]) -> Board:
    board = Board()
    for move in moves:
        board = board.play(move)
    return board


def play_game(first, second, prefix: list[int], seed: int) -> dict:
    board = replay(prefix)
    if board.outcome is not None:
        raise ValueError("terminal opening")
    rng = random.Random(seed)
    moves, decisions = list(prefix), []
    while board.outcome is None:
        bot = first if board.turn == 1 else second
        start = time.perf_counter()
        move = bot.choose(board, rng)
        elapsed = time.perf_counter() - start
        if type(move) is not int or move not in board.legal_moves():
            raise ValueError(f"{bot.name} returned illegal move {move}")
        decisions.append({"bot": bot.name, "seconds": elapsed, **bot.last_info})
        moves.append(move)
        board = board.play(move)
    return {
        "first": first.name,
        "second": second.name,
        "opening": prefix,
        "seed": seed,
        "moves": moves,
        "winner": board.outcome,
        "final_columns": board.encode(),
        "decisions": decisions,
    }


def paired_interval(scores: list[float], seed: int) -> dict:
    n = len(scores)
    mean = sum(scores) / n
    # Each observation is a whole colour-swapped opening pair, not an individual game.
    # This bound remains nondegenerate when every observed game is a win.
    radius = math.sqrt(math.log(40) / (2 * n))
    rng = random.Random(seed)
    samples = sorted(sum(rng.choice(scores) for _ in scores) / n for _ in range(2000))
    return {
        "paired_hoeffding_95": [max(0.0, mean - radius), min(1.0, mean + radius)],
        "paired_bootstrap_95": [samples[49], samples[1949]],
        "note": "Bootstrap can be degenerate for uniform results; Hoeffding is the conservative primary interval.",
    }


def round_robin(
    names: list[str],
    pairs: int,
    seed: int,
    opening_plies: list[int],
    output: Path,
    progress: bool = False,
) -> dict:
    if (
        len(names) < 2
        or len(set(names)) != len(names)
        or pairs < 1
        or not opening_plies
    ):
        raise ValueError("need distinct bots, positive pairs, and opening depths")
    # Identical openings for every matchup, generated before any bot's random choices.
    schedule = [
        (
            opening(seed + index, opening_plies[index % len(opening_plies)]),
            seed + 100000 + 2 * index,
        )
        for index in range(pairs)
    ]
    bots = []
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "mcnn.queuennect4.round_robin.v1",
        "seed": seed,
        "pairs_per_matchup": pairs,
        "opening_plies": opening_plies,
        "column_indexing": "zero-based",
        "openings": [p for p, _ in schedule],
        "matchups": [],
    }
    try:
        for name in names:
            bots.append(make_bot(name))
        report["bot_metadata"] = {bot.name: bot.metadata for bot in bots}
        with (output / "games.jsonl").open("w") as log:
            for a, b in itertools.combinations(bots, 2):
                wdl = [0, 0, 0]
                pair_scores, all_decisions = [], []
                for prefix, game_seed in schedule:
                    pair_points = 0
                    for swapped in (False, True):
                        first, second = (b, a) if swapped else (a, b)
                        game = play_game(
                            first, second, prefix, game_seed + int(swapped)
                        )
                        log.write(json.dumps(game) + "\n")
                        winner = game["winner"]
                        a_side = -1 if swapped else 1
                        point = 0.5 if winner == 0 else float(winner == a_side)
                        wdl[0 if point == 1 else 1 if point == 0.5 else 2] += 1
                        pair_points += point
                        all_decisions.extend(game["decisions"])
                    pair_scores.append(pair_points / 2)
                latencies = {}
                for bot in (a, b):
                    times = sorted(
                        d["seconds"] for d in all_decisions if d["bot"] == bot.name
                    )
                    latencies[bot.name] = {
                        "moves": len(times),
                        "mean_seconds": sum(times) / len(times),
                        "p95_seconds": times[
                            min(len(times) - 1, math.ceil(0.95 * len(times)) - 1)
                        ],
                        "max_seconds": max(times),
                        "over_30_seconds": sum(t >= 30 for t in times),
                    }
                report["matchups"].append(
                    {
                        "a": a.name,
                        "b": b.name,
                        "a_wins": wdl[0],
                        "draws": wdl[1],
                        "a_losses": wdl[2],
                        "a_score": sum(pair_scores) / pairs,
                        **paired_interval(pair_scores, seed),
                        "software_latency": latencies,
                    }
                )
                log.flush()
                if progress:
                    first = a.metadata.get("architecture", a.name)
                    second = b.metadata.get("architecture", b.name)
                    print(
                        f"{first} vs {second}: {sum(pair_scores) / pairs:.1%}",
                        flush=True,
                    )
    finally:
        for bot in bots:
            bot.close()
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
