"""Reproduce the 6x6 refinement in serial, memory-limited stages."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "6x6/refinement"


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True)


def tests(full=False):
    paths = (
        ["binary/tests", "neural/tests", "letters/tests"]
        if full
        else [
            "neural/tests/test_reversi_experiments.py",
            "neural/tests/test_policy_value.py",
            "neural/tests/test_frontier_search.py",
            "neural/tests/test_reversi_larger.py",
        ]
    )
    run("-m", "pytest", *paths, "-q", "-p", "no:cacheprovider")


def evaluate(*args):
    run(
        ROOT / "evaluate.py",
        "--size",
        "6",
        "--folder",
        FOLDER,
        "--split",
        "1",
        "--positions",
        "64",
        "--endgames",
        "64",
        "--fast-search",
        "--search-budget",
        "160",
        "--judge-depth",
        "8",
        "--judge-exact",
        "8",
        "--cached-teacher",
        *args,
    )


def matches(*args):
    run(
        ROOT / "refine_match.py",
        "--folder",
        FOLDER,
        "--select",
        "--split",
        "validation",
        "--openings",
        "16",
        "--opponents",
        "4",
        *args,
    )


def validate():
    tests(full=True)
    run(
        ROOT / "train.py",
        "--size",
        "6",
        "--data",
        FOLDER / "data.npz",
        "--output",
        FOLDER / "models/equivariant64",
        "--hidden",
        "64",
        "--equivariant",
        "--steps",
        "8000",
        "--temperature",
        ".06",
        "--q-weight",
        "12",
        "--select-readout",
        "qmax",
    )
    run(ROOT / "audit.py", "--folder", FOLDER, "--size", "6")
    evaluate("--baseline", ROOT / "6x6/models/binary/network.json")
    matches()


def outcome():
    tests()
    run(
        ROOT / "train.py",
        "--size",
        "6",
        "--data",
        FOLDER / "data.npz",
        "--output",
        FOLDER / "models/wdl64",
        "--hidden",
        "64",
        "--utility",
        "wdl",
        "--steps",
        "8000",
        "--temperature",
        ".06",
        "--q-weight",
        "12",
        "--select-readout",
        "qmax",
    )
    run(ROOT / "audit.py", "--folder", FOLDER, "--size", "6")
    evaluate("--models", "wdl64", "--append")
    matches("--reuse")


def require_cap():
    group = Path("/proc/self/cgroup").read_text().strip().split("::")[1]
    folder = Path("/sys/fs/cgroup") / group.lstrip("/")
    maximum = (folder / "memory.max").read_text().strip()
    if (
        maximum == "max"
        or int(maximum) > 16_000_000_000
        or (folder / "memory.swap.max").read_text().strip() != "0"
    ):
        raise RuntimeError(
            "Run through limited.py: aggregate memory cap <=16 GB and no swap are required"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "collect",
            "train",
            "validate",
            "outcome",
            "freeze",
            "test",
            "report",
            "check",
        ],
    )
    args = p.parse_args()
    require_cap()
    if args.stage == "collect":
        run(ROOT / "refine_data.py", "--games", "400", "--output", FOLDER)
    elif args.stage == "train":
        run(ROOT / "refine_train.py")
    elif args.stage == "validate":
        validate()
    elif args.stage == "outcome":
        outcome()
    elif args.stage == "freeze":
        run(ROOT / "refine_match.py", "--folder", FOLDER, "--freeze")
    elif args.stage == "test":
        run(ROOT / "refine_test.py")
    elif args.stage == "report":
        run(ROOT / "report.py", "--refinement", FOLDER, "--smoke")
    elif args.stage == "check":
        tests(full=True)


if __name__ == "__main__":
    main()
