"""Run the three predeclared architectures for one board size."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=[6, 8], required=True)
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    width = 128 if args.size == 6 else 192
    for name, hidden in (
        ("linear", ()),
        ("binary", (width,)),
        ("deep", (width, width)),
    ):
        folder = root / f"{args.size}x{args.size}"
        command = [
            sys.executable,
            str(root / "train.py"),
            "--size",
            str(args.size),
            "--data",
            str(folder / "data.npz"),
            "--output",
            str(folder / "models" / name),
            "--steps",
            str(args.steps),
            "--hidden",
            *map(str, hidden),
        ]
        if hidden:
            command.append("--carry")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
