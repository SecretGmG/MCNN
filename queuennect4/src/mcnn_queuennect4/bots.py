"""Baseline policies and bounded persistent-process interfaces."""

from __future__ import annotations

import json
import math
import os
import random
import selectors
import subprocess
import tempfile
import time
from pathlib import Path

from .game import Board

PROJECT = Path(__file__).resolve().parents[2]


def search_binary() -> Path:
    return Path(
        os.environ.get(
            "MCNN_Q4_SEARCH", PROJECT / "search/target/release/queuennect4-search"
        )
    )


def build_search() -> None:
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--manifest-path",
            str(PROJECT / "search/Cargo.toml"),
        ],
        check=True,
    )


class LineProcess:
    def __init__(self, command: list[str], timeout: float = 30):
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            bufsize=0,
        )
        self.timeout = timeout
        self.buffer = b""
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def request(self, line: str) -> str:
        self.process.stdin.write((line + "\n").encode())
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self.buffer:
            left = deadline - time.monotonic()
            if left <= 0 or not self.selector.select(max(0, left)):
                self.close()
                raise TimeoutError("bot response timed out")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError("bot process exited without a response")
            self.buffer += data
            if len(self.buffer) > 1_000_000:
                raise RuntimeError("bot response exceeds protocol limit")
        response, self.buffer = self.buffer.split(b"\n", 1)
        return response.decode()

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.selector.close()
        self.log.close()
        for stream in (self.process.stdin, self.process.stdout):
            stream.close()


class Bot:
    def __init__(self, name: str):
        self.name = name
        self.last_info = {}
        self.metadata = {}

    def choose(self, board: Board, rng: random.Random) -> int:
        raise NotImplementedError

    def close(self):
        pass


class RandomBot(Bot):
    def choose(self, board, rng):
        return rng.choice(board.legal_moves())


class TacticalBot(Bot):
    def choose(self, board, rng):
        children = [(col, board.play(col)) for col in board.legal_moves()]
        wins = [col for col, child in children if child.outcome == board.turn]
        if wins:
            return rng.choice(wins)
        survivors = [
            (col, child) for col, child in children if child.outcome != -board.turn
        ]
        safe = [
            col
            for col, child in survivors
            if child.outcome == 0
            or all(
                child.play(reply).outcome != -board.turn
                for reply in child.legal_moves()
            )
        ]
        choices = safe or [col for col, _ in survivors] or list(board.legal_moves())
        center = min(abs(col - 3) for col in choices)
        return rng.choice([col for col in choices if abs(col - 3) == center])


class SearchBot(Bot):
    def __init__(self, name: str, budget: int):
        super().__init__(name)
        if budget < 1:
            raise ValueError("node budget must be positive")
        self.budget = budget
        binary = search_binary()
        if not binary.is_file():
            raise FileNotFoundError(
                "search executable missing; run mcnn-q4 build-search"
            )
        self.engine = LineProcess([str(binary)])

    def choose(self, board, rng):
        response = self.engine.request(
            f"search {self.budget} {board.turn} {board.encode()}"
        )
        fields = response.split()
        if len(fields) != 6 or fields[0] != "move":
            raise RuntimeError(f"invalid search response: {response}")
        move, nodes, depth, score, solved = map(int, fields[1:])
        if nodes > self.budget:
            raise RuntimeError("search exceeded node budget")
        self.last_info = dict(
            nodes=nodes, depth=depth, score=score, solved=bool(solved)
        )
        return move

    def close(self):
        self.engine.close()


class ExternalBot(Bot):
    def __init__(self, name: str, config: Path):
        super().__init__(name)
        settings = json.loads(config.read_text())
        self.metadata = settings.get("metadata", {})
        command = settings["command"]
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(s, str) for s in command)
        ):
            raise ValueError("external command must be a nonempty string array")
        self.engine = LineProcess(command, settings.get("timeout_seconds", 30))

    def choose(self, board, rng):
        response = json.loads(
            self.engine.request(
                json.dumps(
                    {
                        "version": 1,
                        "columns_bottom_first": board.columns,
                        "turn": board.turn,
                        "legal_moves": board.legal_moves(),
                        "observation": board.observation(),
                        "seed": rng.getrandbits(32),
                    }
                )
            )
        )
        if "move" in response:
            move = response["move"]
        else:
            scores = response["scores"]
            if len(scores) != 7 or any(
                type(x) not in (int, float) or not math.isfinite(x) for x in scores
            ):
                raise ValueError("external scores must be seven finite numbers")
            best = max(scores[c] for c in board.legal_moves())
            move = rng.choice([c for c in board.legal_moves() if scores[c] == best])
        if type(move) is not int or move not in board.legal_moves():
            raise ValueError("external bot returned an illegal move")
        return move

    def close(self):
        self.engine.close()


def make_bot(name: str) -> Bot:
    if name == "random":
        return RandomBot(name)
    if name == "tactical":
        return TacticalBot(name)
    if name.startswith("search:"):
        return SearchBot(name, int(name.split(":", 1)[1]))
    if name.startswith("model:"):
        from .neural_bot import NeuralBot

        return NeuralBot(name, name.split(":", 1)[1])
    if name.startswith("external:"):
        return ExternalBot(name, Path(name.split(":", 1)[1]))
    raise ValueError(f"unknown bot: {name}")
