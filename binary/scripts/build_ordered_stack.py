"""Export the folded 8 → 8 → 8 debug stack with the ordered handoff."""

from __future__ import annotations

import argparse
from pathlib import Path

import mcschematic

from mcnn_binary.hardware import write_manifest, write_schematic
from mcnn_binary.v2 import build_folded_layer, build_input_guard, input_launch_phases
from mcnn_binary.v2.folded import PASTE_ORIGIN
from mcnn_binary.v2.input_guard import InputGuard
from mcnn_binary.v2.stack import LAYER_PITCH, assemble_stack, plan_stack
from scripts.folded_fixture import WEIGHTS

# Keep the taps off between frames when all input levers are off.
BIASES = [-2, -1, -4, -3] * 2


def build(
    *, input_guard: bool = False, guard: InputGuard | None = None
) -> tuple[mcschematic.MCSchematic, dict]:
    width = len(WEIGHTS)
    weights = [list(row) for row in WEIGHTS]
    first = build_folded_layer(weights, BIASES, observer_taps=True)
    layout = plan_stack((width, width, width), output_max=1)
    ((wiring, timing),) = layout.handoffs
    source_rows = layout.layers[1].inputs
    second_weights = [[row[source] for source in source_rows] for row in weights]
    second = build_folded_layer(second_weights, BIASES)

    if input_guard:
        if guard is not None:
            raise ValueError("choose either the default guard or an explicit guard")
        guard = build_input_guard(width)
    schematic = assemble_stack((first, second), (wiring,), guard=guard)
    return schematic, {
        "paste_origin": PASTE_ORIGIN,
        "sizes": [width] * 3,
        "weights": [weights, second_weights],
        "biases": BIASES,
        "inputs": [port.input_block for port in guard.ports] if guard else first.inputs,
        **({"input_guard": guard.manifest()} if guard else {}),
        "taps": first.outputs,
        "outputs": [(x, y, z + LAYER_PITCH) for x, y, z in second.outputs],
        "launch_phases_rt": input_launch_phases(width),
        "handoff": timing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input-guard", action="store_true")
    args = parser.parse_args()
    schematic, manifest = build(input_guard=args.input_guard)
    stem = "ordered_debug_8_8_8_guarded" if args.input_guard else "ordered_debug_8_8_8"
    path = write_schematic(
        schematic, args.output / f"{stem}.schem", paste_origin=PASTE_ORIGIN
    )
    write_manifest(path, manifest)


if __name__ == "__main__":
    main()
