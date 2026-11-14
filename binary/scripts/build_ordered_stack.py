"""Export the folded 8 → 8 → 8 debug stack with the ordered handoff."""

from __future__ import annotations

import argparse
from pathlib import Path

import mcschematic

from mcnn_binary.hardware import write_manifest, write_schematic
from mcnn_binary.v2 import build_folded_layer, input_launch_phases
from mcnn_binary.v2.handoff import build_handoff
from mcnn_binary.v2.stack import LAYER_PITCH, join_layers
from scripts.folded_fixture import WEIGHTS

# Keep the taps off between frames when all input levers are off.
BIASES = [-2, -1, -4, -3] * 2


def build() -> tuple[mcschematic.MCSchematic, dict]:
    width = len(WEIGHTS)
    weights = [list(row) for row in WEIGHTS]
    first = build_folded_layer(weights, BIASES, observer_taps=True)
    tap_z = first.outputs[0][2]
    wiring, timing = build_handoff(width, tap_z)
    source_rows = [lane["source"][1] for lane in timing["lanes"]]
    second_weights = [[row[source] for source in source_rows] for row in weights]
    second = build_folded_layer(second_weights, BIASES)

    schematic = join_layers(first, second, wiring)
    return schematic, {
        "sizes": [width] * 3,
        "weights": [weights, second_weights],
        "biases": BIASES,
        "inputs": first.inputs,
        "taps": first.outputs,
        "outputs": [(x, y, z + LAYER_PITCH) for x, y, z in second.outputs],
        "launch_phases_rt": input_launch_phases(width),
        "handoff": timing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    schematic, manifest = build()
    path = write_schematic(schematic, args.output / "ordered_debug_8_8_8.schem")
    write_manifest(path, manifest)


if __name__ == "__main__":
    main()
