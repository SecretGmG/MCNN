"""Export the folded 8 × 8 debug layer and its truth table."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

from mcnn_binary.hardware import write_manifest, write_schematic
from mcnn_binary.v2 import build_folded_layer, input_launch_phases
from mcnn_binary.v2.folded import PASTE_ORIGIN
from scripts.folded_fixture import WEIGHTS

BIASES = (-2, 1, -4, 3, -1, 2, -3, 0)


def cases():
    for bits in product((0, 1), repeat=8):
        scores = [
            b + sum(w * x for w, x in zip(row, bits, strict=True))
            for row, b in zip(WEIGHTS, BIASES, strict=True)
        ]
        yield {
            "inputs": bits,
            "scores": scores,
            "outputs": [int(value > 0) for value in scores],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for the schematic and manifest")
    args = parser.parse_args()
    layer = build_folded_layer(WEIGHTS, BIASES)
    path = write_schematic(layer.schematic, args.output / "folded_debug.schem", paste_origin=PASTE_ORIGIN)

    manifest = {
        "paste_origin": PASTE_ORIGIN,
        "weights": WEIGHTS,
        "biases": BIASES,
        "input_levers": layer.inputs,
        "weight_wall": {
            "origin": [0, 0, 3],
            "size": [8, 8],
            "input_at_column_by_row": [
                [x ^ (y % 2) for x in range(8)] for y in range(8)
            ],
        },
        "output_repeaters": layer.outputs,
        "pipeline": {
            "input_launch_rt": input_launch_phases(len(WEIGHTS[0])),
            "output_sample_rt": list(range(18, 26)),
            "tested_stream": {"period_rt": 4, "vectors": 48},
            "tested_burst": {"period_rt": 2, "vectors": 14},
        },
        "cases": list(cases()),
    }
    write_manifest(path, manifest)


if __name__ == "__main__":
    main()
