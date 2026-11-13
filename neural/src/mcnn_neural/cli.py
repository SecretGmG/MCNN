"""Export a portable typed network using its native hardware sections."""

import argparse

from .builder import Network
from .export import export_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--constant-source", choices=["bookshelf", "barrel"], default="bookshelf"
    )
    args = parser.parse_args()
    print(
        export_network(
            Network.load(args.network),
            args.output,
            constant_source=args.constant_source,
        )
    )


if __name__ == "__main__":
    main()
