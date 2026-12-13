"""Run one experiment job with a hard aggregate memory cap and no swapping.

All descendants share one named systemd user unit. A second concurrent job
using this launcher is refused rather than receiving another memory budget.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess


def command(argv, memory_gb=12):
    if not 0 < memory_gb <= 16:
        raise ValueError("memory limit must be positive and no more than 16 GB")
    if not argv:
        raise ValueError("supply an experiment command after --")
    maximum = int(memory_gb * 1_000_000_000)
    return [
        "systemd-run",
        "--user",
        "--unit=mcnn_reversi_refinement",
        "--collect",
        "--wait",
        "--pipe",
        "-p",
        f"MemoryMax={maximum}",
        "-p",
        f"MemoryHigh={int(maximum * 0.8)}",
        "-p",
        "MemorySwapMax=0",
        "-p",
        "OOMPolicy=kill",
        "-p",
        "CPUQuota=150%",
        "-p",
        "Nice=10",
        "--working-directory=" + os.getcwd(),
        *argv,
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory-gb", type=float, default=12)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    argv = args.command
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not shutil.which("systemd-run"):
        p.error("systemd-run unavailable; refusing an unbounded run")
    try:
        cmd = command(argv, args.memory_gb)
    except ValueError as error:
        p.error(str(error))
    raise SystemExit(subprocess.run(cmd, check=False).returncode)


if __name__ == "__main__":
    main()
