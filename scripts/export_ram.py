"""Export a saved MinecraftNetwork as a stacked event-ROM schematic."""

from __future__ import annotations

import argparse
from pathlib import Path

from mcnn import (
    MinecraftNetwork,
    compile_network_stacked_ram,
    save_rom,
)


def _sign_text(value: str) -> tuple[str, str, str, str]:
    lines = tuple(value.split("|"))
    if len(lines) != 4:
        raise argparse.ArgumentTypeError(
            "sign text must contain four | separated lines"
        )
    return lines[0], lines[1], lines[2], lines[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Artifact from MinecraftNetwork.save")
    parser.add_argument("--output", type=Path, help="Output .schem path")
    parser.add_argument("--manifest", type=Path, help="Output JSON manifest")
    parser.add_argument(
        "--sign",
        action="append",
        default=[],
        type=_sign_text,
        metavar="LINE1|LINE2|LINE3|LINE4",
        help="Add a four-line sign to the top ROM lane; may be repeated",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    network = MinecraftNetwork.load(args.model).eval().project_()
    physicality = network.physicality()
    if not physicality["within_accumulator_limit"]:
        raise ValueError("network exceeds the accumulator or RAM operand range")

    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    if program.duration_rt != timing["first_result_redstone_ticks"]:
        raise RuntimeError("compiled ROM duration does not match network timing")

    output = args.output or args.model.with_name(f"{args.model.stem}_rom.schem")
    manifest = args.manifest or output.with_suffix(".json")
    saved, saved_manifest = save_rom(
        output.parent,
        output.stem,
        program,
        {
            "model": str(args.model),
            "config": network.config.to_dict(),
            "physicality": physicality,
            "timing": timing,
            "program": program.to_dict(),
        },
        sign_texts=args.sign,
        manifest_path=manifest,
    )
    print(saved)
    print(saved_manifest)


if __name__ == "__main__":
    main()
