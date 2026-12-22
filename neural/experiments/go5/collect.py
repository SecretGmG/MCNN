"""Collect fixed-White 5×5 training positions from varied KataGo rollouts."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from game import (
    AREA,
    BLACK,
    MOVES,
    PASS,
    RULES,
    SIZE,
    SYMMETRIES,
    WHITE,
    Policy,
    features,
    legal_mask,
    move_index,
    query,
    tactical_scores,
)
from mcnn.tasks.go import GoBoard


class Analysis:
    def __init__(self, process):
        self.process = process
        self.next_id = 0

    def run(self, boards, visits, *, details=True):
        first = self.next_id
        for board in boards:
            self.process.stdin.write(
                json.dumps(query(board, self.next_id, visits, details=details)) + "\n"
            )
            self.next_id += 1
        self.process.stdin.flush()
        result = [None] * len(boards)
        remaining = len(boards)
        while remaining:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"KataGo closed stdout ({self.process.poll()})")
            row = json.loads(line)
            if "error" in row:
                raise RuntimeError(row)
            if row.get("isDuringSearch") or "moveInfos" not in row:
                continue
            slot = int(row["id"]) - first
            if not 0 <= slot < len(result) or result[slot] is not None:
                raise ValueError("unexpected analysis response ID")
            result[slot] = row
            remaining -= 1
        return result


@contextmanager
def analysis(args, logfile):
    command = [
        str(args.katago),
        "analysis",
        "-model",
        str(args.model),
        "-config",
        str(args.config),
    ]
    if args.home_data:
        command.extend(("-override-config", f"homeDataDir={args.home_data}"))
    with (
        logfile.open("w") as log,
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        ) as process,
    ):
        try:
            yield Analysis(process)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def probabilities(response, legal):
    mask = legal_mask(legal)
    prior = np.where(mask, np.maximum(response["policy"], 0), 0)
    if not prior.sum():
        raise ValueError("KataGo returned no prior for legal moves")
    prior /= prior.sum()
    visits = np.zeros(MOVES)
    score = np.full(MOVES, np.nan)
    for info in response["moveInfos"]:
        move = move_index(info["move"])
        if mask[move]:
            visits[move] = info["visits"]
            score[move] = info["scoreLead"]
    root = visits / visits.sum() if visits.sum() else prior
    search = 0.9 * root + 0.1 * prior
    # A legal move with a small sample receives a small vote in this target.
    finite = visits > 0
    if finite.any():
        score_vote = np.zeros(MOVES)
        s = score[finite]
        score_vote[finite] = np.exp((s - s.max()) / 2) * visits[finite] ** 0.35
        score_target = 0.65 * score_vote / score_vote.sum() + 0.35 * search
    else:
        score_target = search
    return prior, search, score_target, mask, visits, score


def position_key(x, mask):
    """Deduplicate policy-observable states up to rotations and reflections."""
    planes = np.stack((x[:AREA], x[AREA : 2 * AREA], mask[:AREA]))
    return (min(np.packbits(planes[:, t]).tobytes() for t in SYMMETRIES), x[-2])


@dataclass
class Slot:
    index: int
    board: GoBoard
    opponent: str
    random: random.Random


def collect(args, engine):
    rng = np.random.default_rng(args.seed)
    student = Policy(args.student) if args.student else None
    serial = 0
    seen = set()
    if args.reserve:
        with np.load(args.reserve) as original:
            seen.update(
                position_key(x, legal)
                for x, legal in zip(original["x"], original["legal"], strict=True)
            )
    schedules = ["teacher"] * 4 + ["tactical"] * 3 + ["random"] * 3

    def new_game():
        nonlocal serial
        index = serial
        serial += 1
        return Slot(
            index,
            GoBoard(SIZE),
            schedules[index % len(schedules)],
            random.Random(args.seed + index),
        )

    def play_black(slots):
        teacher = []
        for slot in slots:
            board = slot.board
            if board.turn != BLACK:
                continue
            legal = board.legal_moves()
            opening = len(board.history) < 6
            if slot.opponent == "teacher" and (
                not opening or slot.random.random() > 0.54
            ):
                teacher.append(slot)
            elif slot.opponent == "random" and (opening or slot.random.random() < 0.55):
                board.play(slot.random.choice([m for m in legal if m != PASS] or legal))
            else:
                board.play(int(tactical_scores(board, legal, slot.random).argmax()))
        for slot, res in zip(
            teacher,
            engine.run([s.board for s in teacher], args.visits, details=False),
            strict=True,
        ):
            legal = slot.board.legal_moves()
            moves = [move_index(x["move"]) for x in res["moveInfos"]]
            slot.board.play(next((m for m in moves if m in legal), PASS))

    fields = (
        "x",
        "prior",
        "search",
        "score_policy",
        "legal",
        "visits",
        "move_score",
        "margin",
        "ownership",
        "game_id",
        "split",
        "opponent",
    )
    dtypes = (
        np.uint8,
        np.float32,
        np.float32,
        np.float32,
        np.bool_,
        np.uint16,
        np.float32,
        np.float32,
        np.float32,
        np.int32,
        np.uint8,
        np.uint8,
    )

    def positions(split, max_count, budget):
        slots = [new_game() for _ in range(args.parallel)]
        count = 0
        while count < max_count:
            play_black(slots)
            active = []
            for index, slot in enumerate(slots):
                if slot.board.consecutive_passes >= 2 or len(slot.board.history) >= 110:
                    slots[index] = new_game()
                elif slot.board.turn == WHITE:
                    active.append((index, slot))
            responses = engine.run([s.board for _, s in active], budget)
            student_slots = [
                slot
                for _, slot in active
                if student
                and slot.index % args.student_every == 0
                and len(slot.board.history) > 6
            ]
            student_scores = {
                slot.index: score
                for slot, score in zip(
                    student_slots,
                    student.scores([s.board for s in student_slots])
                    if student_slots
                    else [],
                    strict=True,
                )
            }
            for (index, slot), response in zip(active, responses, strict=True):
                board = slot.board
                legal = board.legal_moves()
                prior, search, score_policy, mask, visits, score = probabilities(
                    response, legal
                )
                x = features(board)
                key = position_key(x, mask)
                if key not in seen:
                    seen.add(key)
                    yield (
                        x,
                        prior,
                        search,
                        score_policy,
                        mask,
                        visits,
                        score,
                        response["rootInfo"]["scoreLead"],
                        response["ownership"],
                        slot.index,
                        split,
                        ("teacher", "tactical", "random").index(slot.opponent),
                    )
                    count += 1
                    if count % 1000 == 0:
                        print(
                            f"split {split} {count}/{max_count} rows, {serial} games",
                            flush=True,
                        )
                if slot.index in student_scores and slot.random.random() < 0.85:
                    move = max(legal, key=lambda m: student_scores[slot.index][m])
                elif slot.random.random() < 0.10:
                    move = slot.random.choice([m for m in legal if m != PASS] or legal)
                else:
                    temp = 1.15 if len(board.history) < 10 else 0.78
                    p = search ** (1 / temp)
                    move = int(rng.choice(MOVES, p=p / p.sum()))
                board.play(move)
                if board.consecutive_passes >= 2 or len(board.history) >= 110:
                    slots[index] = new_game()
                if count >= max_count:
                    return

    held = [
        *positions(1, args.validation, args.validation_visits),
        *positions(2, args.test, args.test_visits),
    ]
    targets = set(args.positions)
    training = []
    for record in positions(0, max(targets), args.visits):
        training.append(record)
        if len(training) not in targets:
            continue
        columns = zip(*training, *held, strict=True)
        dataset = {
            key: np.asarray(values, dtype=kind)
            for key, values, kind in zip(fields, columns, dtypes, strict=True)
        }
        # Preserve numeric game IDs and rule settings for reproducibility.
        dataset["rules"] = np.asarray(json.dumps(RULES))
        dataset["seed"] = np.asarray(args.seed)
        dataset["visits_budget"] = np.asarray(
            (args.visits, args.validation_visits, args.test_visits)
        )
        path = args.output / f"go5_{len(training)}.npz"
        temporary = path.with_suffix(".pending.npz")
        np.savez_compressed(temporary, **dataset)
        temporary.replace(path)
        print(f"saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for s in ("katago", "model", "output"):
        parser.add_argument("--" + s, type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("katago.cfg")
    )
    parser.add_argument("--student", type=Path)
    parser.add_argument(
        "--student-every",
        type=int,
        default=4,
        help="Use the student on White turns in every Nth rollout",
    )
    parser.add_argument(
        "--reserve", type=Path, help="Exclude positions found in a prior collection"
    )
    parser.add_argument("--home-data", type=Path)
    parser.add_argument("--seed", type=int, default=53071)
    parser.add_argument("--parallel", type=int, default=64)
    parser.add_argument("--visits", type=int, default=12)
    parser.add_argument("--validation-visits", type=int, default=24)
    parser.add_argument("--test-visits", type=int, default=72)
    parser.add_argument("--validation", type=int, default=1800)
    parser.add_argument("--test", type=int, default=1800)
    parser.add_argument(
        "--positions", type=int, nargs="+", default=(20000, 50000, 100000)
    )
    args = parser.parse_args()
    if (
        min(
            args.parallel,
            args.visits,
            args.validation_visits,
            args.test_visits,
            args.student_every,
            *args.positions,
        )
        < 1
        or min(args.validation, args.test) < 0
    ):
        parser.error("all counts and visit budgets must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    with analysis(args, args.output / "katago.log") as engine:
        collect(args, engine)


if __name__ == "__main__":
    main()
