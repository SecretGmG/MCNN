"""Predeclared compact 6x6 candidates; run only through limited.py."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Controls isolate stronger data from changed width/copy and calibration losses.
RECIPES = {
    "linear": ((), False, 0.06, 12, "qmax"),
    "control128": ((128,), True, 0.12, 4, "value"),
    "binary48": ((48,), False, 0.06, 12, "qmax"),
    "binary64": ((64,), False, 0.06, 12, "qmax"),
    "binary96": ((96,), False, 0.06, 12, "qmax"),
    "binary128": ((128,), False, 0.06, 12, "qmax"),
    "carry128": ((128,), True, 0.06, 12, "qmax"),
    "deep64": ((64, 64), False, 0.06, 12, "qmax"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder",
        type=Path,
        default=Path(__file__).resolve().parent / "6x6/refinement",
    )
    p.add_argument("--models", nargs="+", choices=list(RECIPES), default=list(RECIPES))
    p.add_argument("--steps", type=int, default=8000)
    args = p.parse_args()
    script = Path(__file__).with_name("train.py")
    for name in args.models:
        hidden, carry, temp, qweight, selection = RECIPES[name]
        command = [
            sys.executable,
            str(script),
            "--size",
            "6",
            "--data",
            str(args.folder / "data.npz"),
            "--output",
            str(args.folder / "models" / name),
            "--steps",
            str(args.steps),
            "--hidden",
            *map(str, hidden),
            "--temperature",
            str(temp),
            "--q-weight",
            str(qweight),
            "--select-readout",
            selection,
        ]
        if carry:
            command.append("--carry")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
