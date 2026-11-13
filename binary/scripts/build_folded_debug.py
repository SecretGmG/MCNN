"""Export the folded 8 × 8 debug layer and its truth table."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import mcschematic

from mcnn_binary.folded import build_folded_layer

# Neighboring inputs have different weights, with both signs on each rail.
PATTERN = (9, -6, 4, -8, 11, -3, 6, -12)
WEIGHTS = tuple(PATTERN[i:] + PATTERN[:i] for i in range(8))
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
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    layer = build_folded_layer(WEIGHTS, BIASES)
    layer.schematic.save(str(output), "folded_debug", mcschematic.Version.JE_1_21_5)

    manifest = {
        "weights": WEIGHTS,
        "biases": BIASES,
        "input_levers": layer.inputs,
        "output_repeaters": layer.outputs,
        "cases": list(cases()),
    }
    (output / "folded_debug.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
