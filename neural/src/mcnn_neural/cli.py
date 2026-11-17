"""Export a portable typed network to folded v2 hardware."""

import argparse
from pathlib import Path

from mcnn_binary.v2.stack import load_stack_layout

from .builder import Network
from .export import export_network as export_sections
from .folded import export_folded, idle_low_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--sections", action="store_true", help="use the older mixed/ternary section exporter"
    )
    parser.add_argument("--constant-source", choices=["bookshelf", "barrel"])
    parser.add_argument("--full-weight-range", action="store_true")
    parser.add_argument("--input-guard", action="store_true", help="add the clocked folded-v2 input register")
    parser.add_argument("--with-input-screen", action="store_true", help="add a screen and input guard")
    parser.add_argument("--weights-only", action="store_true", help="export only learned bookshelf values")
    args = parser.parse_args()
    if args.constant_source and not args.sections:
        parser.error("--constant-source applies to --sections; folded v2 uses bookshelves")
    if args.full_weight_range and args.sections:
        parser.error("--full-weight-range applies to folded v2 only")
    if (args.input_guard or args.with_input_screen or args.weights_only) and args.sections:
        parser.error("--input-guard, --with-input-screen, and --weights-only apply to folded v2 only")
    network = Network.load(args.network)
    if args.sections:
        print(export_sections(network, args.output, constant_source=args.constant_source or "bookshelf"))
    else:
        layout_file = args.network.with_name("layout.json")
        layout = load_stack_layout(layout_file) if layout_file.is_file() else None
        for path in export_folded(
            idle_low_network(network), args.output, layout=layout,
            full_weight_range=args.full_weight_range, input_guard=args.input_guard,
            with_input_screen=args.with_input_screen, weights_only=args.weights_only,
        ):
            print(path)


if __name__ == "__main__":
    main()
