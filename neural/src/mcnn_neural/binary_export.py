"""Select the physical layout for dense binary checkpoints."""

from __future__ import annotations

from pathlib import Path

from mcnn_binary.v2.stack import StackLayout

from .builder import Network
from .folded import binary_stages
from .snake import export_snake


def export_binary(
    network: Network,
    output: str | Path,
    *,
    layout: StackLayout | None = None,
    variant: str | None = None,
    facing: str | None = None,
    input_guard: bool = False,
    with_input_screen: bool = False,
    weights_only: bool = False,
):
    """Export a fast snake by default, retaining the chosen input interface."""
    if layout and layout.layers[0].full_weight_range:
        raise ValueError(
            "Full-range plans require their original column order. "
            "Use mcnn_neural.folded.export_folded with the saved layout."
        )
    stages = binary_stages(network)
    if layout:
        widths = (network.input.width, *(len(a.weights) for a, _ in stages))
        if layout.widths != widths or layout.layers[-1].output_max != len(
            stages[-1][1].thresholds[0]
        ):
            raise ValueError(
                "Network dimensions or output range differ from the training plan"
            )
    if any(abs(w) > 15 for affine, _ in stages for row in affine.weights for w in row):
        raise ValueError(
            "Fast and slow support weights within ±15. Use export_folded for full-range weights."
        )
    return export_snake(
        network,
        output,
        variant="fast" if variant is None else variant,
        screen=with_input_screen,
        facing=facing,
        bare=not (input_guard or with_input_screen),
        controls=False,
        weights_only=weights_only,
    )
