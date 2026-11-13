"""Frozen tactical positions and independently solved late-game cases."""

from __future__ import annotations

import json
import random
import time
from functools import lru_cache
from pathlib import Path

from .bots import PROJECT, make_bot
from .game import Board


def classify(board: Board) -> dict:
    children = {c: board.play(c) for c in board.legal_moves()}
    wins = [c for c, child in children.items() if child.outcome == board.turn]
    self_losses = [c for c, child in children.items() if child.outcome == -board.turn]
    reply_losses = [
        c
        for c, child in children.items()
        if child.outcome is None
        and any(
            child.play(reply).outcome == -board.turn for reply in child.legal_moves()
        )
    ]
    safe = [c for c in children if c not in self_losses and c not in reply_losses]
    return dict(
        wins=wins, self_losses=self_losses, reply_losses=reply_losses, safe=safe
    )


@lru_cache(maxsize=100000)
def exact_value(board: Board) -> int:
    if board.outcome is not None:
        return board.outcome * board.turn
    return max(-exact_value(board.play(c)) for c in board.legal_moves())


def generate_suite(
    path: Path, positions: int = 200, late_positions: int = 12, seed: int = 2026
) -> dict:
    if positions < 1 or not 0 <= late_positions <= positions:
        raise ValueError("invalid suite counts")
    rng = random.Random(seed)
    pools = {"wins": [], "self_losses": [], "reply_losses": [], "quiet": [], "late": []}
    seen = set()
    for game in range(max(100, positions * 2)):
        board = Board()
        history = []
        while board.outcome is None:
            key = (board.columns, board.turn)
            if history and key not in seen:
                seen.add(key)
                empties = 42 - sum(map(len, board.columns))
                item = dict(
                    columns=board.encode(),
                    turn=board.turn,
                    game_id=game,
                    history=list(history),
                )
                if empties <= 6:
                    pools["late"].append(item)
                elif rng.random() < 0.2:
                    info = classify(board)
                    category = next(
                        (
                            name
                            for name in ("self_losses", "wins", "reply_losses")
                            if info[name]
                        ),
                        "quiet",
                    )
                    pools[category].append(item)
            children = [(c, board.play(c)) for c in board.legal_moves()]
            ongoing = [(c, b) for c, b in children if b.outcome is None]
            # Deliberately continue nonterminal play to reach rare endgame positions.
            move, board = rng.choice(ongoing or children)
            history.append(move)
        if (
            len(pools["late"]) >= late_positions * 3
            and sum(len(pools[k]) for k in pools if k != "late") >= positions * 3
        ):
            break
    for pool in pools.values():
        rng.shuffle(pool)
    selected = pools["late"][:late_positions]
    ordinary = [pools[k] for k in ("wins", "self_losses", "reply_losses", "quiet")]
    while len(selected) < positions and any(ordinary):
        for pool in ordinary:
            if pool and len(selected) < positions:
                selected.append(pool.pop())
    cases = []
    for index, item in enumerate(selected):
        board = Board.decode(item["columns"], item["turn"])
        case = {"id": index, **item, **classify(board)}
        if 42 - sum(map(len, board.columns)) <= 6:
            case["exact_move_values"] = {
                str(c): -exact_value(board.play(c)) for c in board.legal_moves()
            }
        cases.append(case)
    exact_value.cache_clear()
    result = {
        "format": "mcnn.queuennect4.suite.v1",
        "seed": seed,
        "column_indexing": "zero-based",
        "positions": cases,
        "sampling": "Reachable histories; continuing nonterminal moves deliberately overrepresents late games. Stratified tactical sample, not a natural-play distribution.",
        "exact_cases": sum("exact_move_values" in c for c in cases),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def evaluate_suite(
    path: Path, names: list[str], output: Path, seed: int = 2026
) -> dict:
    suite = json.loads(path.read_text())
    if suite.get("format") != "mcnn.queuennect4.suite.v1":
        raise ValueError("unsupported suite")
    results = []
    for name in names:
        bot = make_bot(name)
        counts = dict(
            positions=0,
            winning_positions=0,
            missed_wins=0,
            avoidable_self_losses=0,
            self_loss_opportunities=0,
            avoidable_reply_losses=0,
            reply_loss_opportunities=0,
            exact_positions=0,
            exact_optimal=0,
        )
        details = []
        try:
            for case in suite["positions"]:
                board = Board.decode(case["columns"], case["turn"])
                if (
                    board.winning_cells()[1]
                    or board.winning_cells()[-1]
                    or not board.legal_moves()
                ):
                    raise ValueError("suite contains terminal position")
                # Recompute tactics with the independent rules, rather than trusting labels.
                info = classify(board)
                start = time.perf_counter()
                move = bot.choose(board, random.Random(seed + case["id"]))
                if type(move) is not int or move not in board.legal_moves():
                    raise ValueError("bot returned illegal move")
                counts["positions"] += 1
                counts["winning_positions"] += bool(info["wins"])
                counts["missed_wins"] += bool(info["wins"] and move not in info["wins"])
                self_opportunity = bool(
                    info["self_losses"]
                    and len(info["self_losses"]) < len(board.legal_moves())
                )
                counts["self_loss_opportunities"] += self_opportunity
                counts["avoidable_self_losses"] += bool(
                    self_opportunity and move in info["self_losses"]
                )
                reply_opportunity = bool(info["reply_losses"] and info["safe"])
                counts["reply_loss_opportunities"] += reply_opportunity
                counts["avoidable_reply_losses"] += bool(
                    reply_opportunity and move in info["reply_losses"]
                )
                exact = case.get("exact_move_values")
                if exact is not None:
                    counts["exact_positions"] += 1
                    counts["exact_optimal"] += exact[str(move)] == max(exact.values())
                details.append(
                    {
                        "id": case["id"],
                        "move": move,
                        "seconds": time.perf_counter() - start,
                        **bot.last_info,
                    }
                )
        finally:
            bot.close()
        results.append({"bot": name, **counts, "decisions": details})
    try:
        suite_reference = str(path.resolve().relative_to(PROJECT))
    except ValueError:
        suite_reference = str(path)
    report = {
        "format": "mcnn.queuennect4.suite_results.v1",
        "suite": suite_reference,
        "seed": seed,
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report
