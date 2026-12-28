"""Export a portable typed network to a binary snake by default."""

import argparse
from pathlib import Path

from mcnn_binary.v2.stack import load_stack_layout

from .binary_export import export_binary
from .builder import Network
from .export import export_network as export_sections
from .snake import add_layout_options


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--sections",
        action="store_true",
        help="use the older mixed/ternary section exporter",
    )
    parser.add_argument("--constant-source", choices=["bookshelf", "barrel"])
    parser.add_argument(
        "--input-guard", action="store_true", help="add the clocked input register"
    )
    parser.add_argument(
        "--with-input-screen", action="store_true", help="add a screen and input guard"
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="export only learned bookshelf values",
    )
    add_layout_options(parser)
    args = parser.parse_args(argv)
    if args.constant_source and not args.sections:
        parser.error("--constant-source requires --sections")
    layout_options = args.facing, args.argmax, args.display
    if any(layout_options) and args.sections:
        parser.error("--facing, --argmax and --display require binary export")
    if (
        args.input_guard or args.with_input_screen or args.weights_only
    ) and args.sections:
        parser.error(
            "--input-guard, --with-input-screen, and --weights-only require binary export"
        )
    network = Network.load(args.network)
    if args.sections:
        print(
            export_sections(
                network,
                args.output,
                constant_source=args.constant_source or "bookshelf",
            )
        )
    else:
        layout_file = args.network.with_name("layout.json")
        layout = load_stack_layout(layout_file) if layout_file.is_file() else None
        for path in export_binary(
            network,
            args.output,
            layout=layout,
            facing=args.facing,
            input_guard=args.input_guard,
            with_input_screen=args.with_input_screen,
            weights_only=args.weights_only,
            argmax=args.argmax,
            display=args.display,
        ):
            print(path)


if __name__ == "__main__":
    main()
