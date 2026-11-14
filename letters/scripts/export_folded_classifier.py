"""Export a two-layer binary classifier with ordered threshold outputs in v2."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

from mcnn_binary.hardware import write_manifest, write_schematic
from mcnn_binary.v2 import build_folded_layer, input_launch_phases
from mcnn_binary.v2.handoff import build_handoff
from mcnn_binary.v2.stack import LAYER_PITCH, join_layers
from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network


def export(network: Network, output: Path) -> tuple[Path, Path]:
    match network.modules:
        case [BinaryAffine() as hidden, MonotonicActivation() as step,
              BinaryAffine() as scores, MonotonicActivation() as quantizer]:
            pass
        case _:
            raise ValueError("expected a binary hidden layer and a thresholded score layer")
    if network.input.maximum != 1 or any(len(row) != 1 for row in step.thresholds):
        raise ValueError("the folded handoff requires binary inputs and hidden outputs")
    if len(quantizer.thresholds[0]) != 15:
        raise ValueError("the folded hex readout requires 15 thresholds per class")

    # For integer scores, complementing (score > 0) is equivalent to
    # testing (1 - score > 0). This makes every physical hidden bit idle low.
    idle_bias = [
        bias - row[0]
        for bias, row in zip(hidden.bias, step.thresholds, strict=True)
    ]
    complemented = {i for i, bias in enumerate(idle_bias) if bias > 0}
    first = build_folded_layer(
        [tuple(-w for w in row) if i in complemented else row
         for i, row in enumerate(hidden.weights)],
        [1 - bias if i in complemented else bias for i, bias in enumerate(idle_bias)],
        observer_taps=True,
    )
    wiring, timing = build_handoff(len(first.outputs), first.outputs[0][2])
    order = [lane["source"][1] for lane in timing["lanes"]]
    # Substitute h = 1 - physical_h for complemented inputs, then apply
    # the physical lane order and absorb the first threshold into the bias.
    score_weights = [
        [-row[i] if i in complemented else row[i] for i in order]
        for row in scores.weights
    ]
    score_biases = [
        bias + sum(row[i] for i in complemented) - thresholds[0]
        for row, bias, thresholds in zip(
            scores.weights, scores.bias, quantizer.thresholds, strict=True
        )
    ]
    second = build_folded_layer(
        score_weights,
        score_biases,
        threshold_gaps=[
            [right - left for left, right in pairwise(row)]
            for row in quantizer.thresholds
        ],
    )
    schematic = join_layers(first, second, wiring)
    path = write_schematic(schematic, output)
    low, high = schematic.getStructure().getBounds()
    return path, write_manifest(path, {
        "format": "mcnn.binary.folded_classifier.v2",
        "name": network.name,
        "metadata": network.metadata,
        "sizes": [len(first.inputs), len(first.outputs), len(second.outputs)],
        "bounds": {"min": low, "max": high},
        "placed_blocks": len(schematic.getStructure().getBlockStates()),
        "inputs": first.inputs,
        "input_launch_phases_rt": input_launch_phases(len(first.inputs)),
        "handoff": timing,
        "complemented_hidden_neurons": sorted(complemented),
        "initial_state": "All input levers off. Reset every handoff bulb to unlit after paste.",
        "input_protocol": "Launch inputs at the listed phases and hold each bit until it changes.",
        "output_protocol": "Each output comparator provides one class score as signal strength 0–15. The class selector is external.",
        "outputs": [(x, y, z + LAYER_PITCH) for x, y, z in second.outputs],
        "output_thresholds": quantizer.thresholds,
        "output_taps": [[(x, y, z + LAYER_PITCH) for x, y, z in row]
                        for row in second.threshold_taps],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for path in export(Network.load(args.network), args.output):
        print(path)


if __name__ == "__main__":
    main()
