"""Parallel snake exporter for MCNN's typed binary networks."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

from mcnn_binary.placement import FACINGS, place
from mcnn_binary.snake import assemble, save

from mcnn_neural.builder import Network
from mcnn_neural.folded import binary_stages, complement_inputs, idle_low_network


def add_layout_options(parser):
    parser.add_argument(
        "--facing",
        choices=FACINGS,
        help="Screen direction. South aligns the run switch to the reference. Bare exports keep the first tower as origin. East restores the original export.",
    )
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument(
        "--fast",
        dest="variant",
        action="store_const",
        const="fast",
        help="use the 11-block rail turn with the bottom output first (default)",
    )
    choices.add_argument(
        "--slow",
        dest="variant",
        action="store_const",
        const="slow",
        help="use the compact 9-block observer turn",
    )


def lower(
    network: Network,
    *,
    screen=False,
    variant="fast",
    controls=True,
    bare=False,
    facing=None,
):
    """Preserve the logical scores through input inversion and hidden permutations."""
    if variant not in ("fast", "slow"):
        raise ValueError(f"Unknown snake layout {variant!r}. Choose fast or slow.")
    if facing is None:
        facing = "south" if screen else "east"
    source_hash = network.fingerprint()
    shape = None
    if screen:
        image = network.metadata.get("image")
        if (
            not isinstance(image, (list, tuple))
            or len(image) != 2
            or any(type(v) is not int or v < 1 for v in image)
        ):
            raise ValueError(
                "Screen input requires positive [rows, columns] image metadata"
            )
        shape = tuple(image)
        network = complement_inputs(network)
    pairs = binary_stages(idle_low_network(network))
    layers = []
    for affine, activation in pairs:
        layers.append(
            (
                affine.weights,
                [
                    b - t[0]
                    for b, t in zip(affine.bias, activation.thresholds, strict=True)
                ],
            )
        )
    thresholds = pairs[-1][1].thresholds
    maximum = len(thresholds[0])
    if maximum not in (1, 15):
        raise ValueError("A snake needs a binary or a 15-threshold output")
    gaps = None
    if maximum == 15:
        gaps = [[b - a for a, b in pairwise(row)] for row in thresholds]
    blocks, info = assemble(
        layers,
        screen_shape=shape,
        fast=variant == "fast",
        gaps=gaps,
        reflect_screen=facing == "south",
        controls=controls,
        bare=bare,
    )
    info.update(
        name=network.name,
        metadata=network.metadata,
        output_thresholds=thresholds,
        network_sha256=source_hash,
    )
    return place(blocks, info, facing)


def export_snake(
    network: Network,
    output: str | Path,
    *,
    screen=False,
    variant="fast",
    weights_only=False,
    controls=True,
    bare=False,
    facing=None,
):
    blocks, info = lower(
        network,
        screen=screen,
        variant=variant,
        facing=facing,
        controls=controls,
        bare=bare,
    )
    return save(blocks, info, output, weights_only=weights_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--screen",
        action="store_true",
        help="Use the editable screen in place of button inputs",
    )
    add_layout_options(parser)
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="Only replace shelves on an identical snake layout",
    )
    a = parser.parse_args()
    for p in export_snake(
        Network.load(a.network),
        a.output,
        screen=a.screen,
        variant=a.variant or "fast",
        facing=a.facing,
        weights_only=a.weights_only,
    ):
        print(p)


if __name__ == "__main__":
    main()
