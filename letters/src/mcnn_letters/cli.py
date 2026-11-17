"""Current classifier commands: train, export and serve."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "train", "export", "serve"])
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    from .webapp import main as serve_main
    from .workflow import export_main, plan_main, train_main

    {"plan": plan_main, "train": train_main, "export": export_main, "serve": serve_main}[command](argv[1:])


if __name__ == "__main__":
    main()
