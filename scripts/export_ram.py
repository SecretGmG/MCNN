"""Export a saved MinecraftNetwork as a stacked event-ROM schematic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcnn import (
    MinecraftNetwork,
    compile_network_stacked_ram,
    save_stacked_ram_schematic,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Artifact from MinecraftNetwork.save")
    parser.add_argument("--output", type=Path, help="Output .schem path")
    parser.add_argument("--manifest", type=Path, help="Output JSON manifest")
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
    saved = save_stacked_ram_schematic(program, output)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "model": str(args.model),
                "config": network.config.to_dict(),
                "physicality": physicality,
                "timing": timing,
                "program": program.to_dict(),
            },
            indent=2,
        )
        + "\n",
        encoding="ascii",
    )
    print(saved)
    print(manifest)


if __name__ == "__main__":
    main()
