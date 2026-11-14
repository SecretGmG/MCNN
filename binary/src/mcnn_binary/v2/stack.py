"""Join folded binary layers with the ordered observer handoff."""

from __future__ import annotations

import mcschematic

from ..hardware import GRAY, Position
from .folded import FoldedLayer

LAYER_PITCH = 9


def join_layers(
    first: FoldedLayer, second: FoldedLayer, wiring: dict[Position, str]
) -> mcschematic.MCSchematic:
    """Join two aligned layers using wiring already laid out from the first tap."""
    blocks: dict[Position, str] = {}
    for layer, offset in ((first, 0), (second, LAYER_PITCH)):
        for pos in layer.schematic.getStructure().getBlockStates():
            x, y, z = pos
            blocks[x, y, z + offset] = layer.schematic.getBlockDataAt(pos)

    for x, y, lever_z in second.inputs:
        del blocks[x, y, lever_z + LAYER_PITCH]
        del blocks[x, y, LAYER_PITCH + 2]
    for x, y, _ in second.inputs[1::2]:
        del blocks[x, y, LAYER_PITCH + 4]
        del blocks[x - 1, y, LAYER_PITCH + 4]

    tap_z = first.outputs[0][2]
    for pos, state in wiring.items():
        x, y, z = pos
        if pos in blocks:
            raise ValueError(f"ordered handoff overlaps a folded layer at {pos}")
        if "copper_bulb" in state and z in (tap_z + 1, tap_z + 2):
            rail_z = tap_z if z == tap_z + 1 else LAYER_PITCH
            if blocks.get((x, y, rail_z)) == GRAY:
                raise ValueError(f"bulb faces a subtraction-rail support at {pos}")
        blocks[pos] = state

    schematic = mcschematic.MCSchematic()
    for pos, block in blocks.items():
        schematic.setBlock(pos, block)
    return schematic
