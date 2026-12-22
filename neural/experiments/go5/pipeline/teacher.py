"""Small bounded CPU KataGo analysis connection, using complete real histories."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

RULES = {
    "ko": "POSITIONAL",
    "scoring": "AREA",
    "tax": "NONE",
    "suicide": False,
    "hasButton": False,
    "friendlyPassOk": False,
    "whiteHandicapBonus": "0",
}
ARCHIVE = (
    Path.home() / "Workspace/archives/mcnn-retirement-2026-11-13/mcnn-retired/tools"
)
DEFAULT_BINARY = ARCHIVE / "katago/squashfs-root/usr/bin/katago"
DEFAULT_MODEL = ARCHIVE / "teacher.txt.gz"


def move_name(move):
    return "pass" if move == 25 else f"{chr(65 + move % 5)}{5 - move // 5}"


def move_index(move):
    return (
        25
        if move.lower() == "pass"
        else (5 - int(move[1:])) * 5 + ord(move[0].upper()) - 65
    )


class Teacher:
    def __init__(
        self, binary=DEFAULT_BINARY, model=DEFAULT_MODEL, config=None, log=None
    ):
        self.binary = Path(binary)
        self.model = Path(model)
        self.config = Path(config or Path(__file__).with_name("katago.cfg"))
        self.log_path = Path(log or Path("/tmp/mcnn_go5_teacher.log"))
        self.sequence = 0

    def __enter__(self):
        env = os.environ.copy()
        lib = self.binary.parent.parent / "lib"
        if lib.exists():
            env["LD_LIBRARY_PATH"] = str(lib)
        self.log = self.log_path.open("w")
        self.process = subprocess.Popen(
            [
                str(self.binary),
                "analysis",
                "-model",
                str(self.model),
                "-config",
                str(self.config),
                "-override-config",
                "homeDataDir=/tmp/mcnn_go5_teacher",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env=env,
        )
        return self

    def __exit__(self, *exc):
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.log.close()

    def run(self, records, visits):
        all_results = []
        for start in range(0, len(records), 16):
            group = records[start : start + 16]
            first = self.sequence
            for record in group:
                request = {
                    "id": str(self.sequence),
                    "boardXSize": 5,
                    "boardYSize": 5,
                    "komi": 0,
                    "rules": RULES,
                    "moves": [
                        ["B" if i % 2 == 0 else "W", move_name(m)]
                        for i, m in enumerate(record)
                    ],
                    "maxVisits": visits,
                    "includePolicy": True,
                    "includeOwnership": False,
                }
                self.sequence += 1
                self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            results = [None] * len(group)
            remaining = len(group)
            while remaining:
                line = self.process.stdout.readline()
                if not line:
                    raise RuntimeError(
                        f"KataGo exited ({self.process.poll()}), see {self.log_path}"
                    )
                response = json.loads(line)
                if "error" in response:
                    raise RuntimeError(response)
                if response.get("isDuringSearch") or "moveInfos" not in response:
                    continue
                index = int(response["id"]) - first
                if not 0 <= index < len(group) or results[index] is not None:
                    raise ValueError("unexpected teacher response")
                results[index] = response
                remaining -= 1
            all_results.extend(results)
        return all_results


def teacher_move(response, legal):
    for info in sorted(response["moveInfos"], key=lambda row: row.get("order", 0)):
        move = move_index(info["move"])
        if move in legal:
            return move
    raise ValueError("teacher supplied no locally legal move")
