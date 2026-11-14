"""Export a binary checkpoint as a circuit schematic and interface manifest."""

import argparse
from pathlib import Path

from mcnn_binary import BinaryNetwork
from mcnn_binary.v1.schematic import export_network


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--constant-source", choices=("barrel", "bookshelf"), default="barrel"
    )
    args = parser.parse_args()
    path = args.output or args.model.with_suffix(".schem")
    for output in export_network(
        BinaryNetwork.load(args.model), path, constant_source=args.constant_source
    ):
        print(output)


if __name__ == "__main__":
    main()
