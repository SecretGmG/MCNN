"""Plan and assemble folded binary layers with ordered observer handoffs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mcschematic

from ..hardware import GRAY, Position
from .folded import (
    MAX,
    FoldedLayer,
    build_folded_layer,
    input_launch_phases,
    weight_slope,
)
from .handoff import build_handoff
from .input_guard import InputGuard

LAYER_PITCH = 9


@dataclass(frozen=True)
class LayerLayout:
    inputs: tuple[int, ...]  # Logical input index at each physical column.
    outputs: int
    output_max: int
    full_weight_range: bool = False

    @property
    def max_weight_shelf(self) -> int:
        return MAX if self.full_weight_range else 30

    def slopes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(weight_slope(y, len(self.inputs)) for y in range(self.outputs))

    def weight_bounds(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        shelf_max = self.max_weight_shelf
        return tuple(
            tuple(
                (15 - shelf_max, 15) if sign == 1 else (-15, shelf_max - 15)
                for sign in row
            )
            for row in self.slopes()
        )

    @property
    def outbound_excess_budget(self) -> int:
        return MAX - 1 - 15 * (len(self.inputs) // 2)


@dataclass(frozen=True)
class StackLayout:
    layers: tuple[LayerLayout, ...]
    handoffs: tuple[tuple[dict[Position, str], dict], ...]

    @property
    def widths(self) -> tuple[int, ...]:
        return (len(self.layers[0].inputs), *(layer.outputs for layer in self.layers))

    def to_dict(self) -> dict:
        return {
            "format": "mcnn.binary.folded_layout.v2",
            "widths": self.widths,
            "full_weight_range": self.layers[0].full_weight_range,
            "input_launch_phases_rt": input_launch_phases(self.widths[0]),
            "handoff_frame_offsets_rt": [
                timing["frame_start_rt"] for _, timing in self.handoffs
            ],
            "layers": [
                {
                    "physical_to_logical_inputs": layer.inputs,
                    "output_max": layer.output_max,
                    "weight_bounds_in_physical_order": layer.weight_bounds(),
                    "outbound_excess_budget": layer.outbound_excess_budget,
                    "idle_low": i < len(self.layers) - 1,
                }
                for i, layer in enumerate(self.layers)
            ],
        }


def plan_stack(
    widths: tuple[int, ...], *, output_max: int = 15, full_weight_range: bool = False
) -> StackLayout:
    if len(widths) < 2 or any(type(n) is not int or n < 4 or n % 4 for n in widths):
        raise ValueError("folded stack widths must all be positive multiples of four")
    if output_max not in (1, 15):
        raise ValueError("folded stacks support binary or hex outputs")
    order = tuple(range(widths[0]))
    layers = []
    handoffs = []
    for i, width in enumerate(widths[1:]):
        last = i == len(widths) - 2
        layers.append(
            LayerLayout(order, width, output_max if last else 1, full_weight_range)
        )
        if not last:
            wiring, timing = build_handoff(width, 6)
            handoffs.append((wiring, timing))
            order = tuple(lane["source"][1] for lane in timing["lanes"])
    return StackLayout(tuple(layers), tuple(handoffs))


def load_stack_layout(path: str | Path) -> StackLayout:
    saved = json.loads(Path(path).read_text())
    # Plans saved before the weight policy was explicit used full bounds.
    full_weight_range = saved.setdefault("full_weight_range", True)
    if type(full_weight_range) is not bool:
        raise ValueError("full_weight_range must be a boolean")
    layout = plan_stack(
        tuple(saved["widths"]),
        output_max=saved["layers"][-1]["output_max"],
        full_weight_range=full_weight_range,
    )
    if saved != json.loads(json.dumps(layout.to_dict())):
        raise ValueError(
            "layout differs from the current folded builder; regenerate it"
        )
    return layout


def validate_geometry(layout: StackLayout) -> None:
    """Check the planned clearances before committing to training."""
    layers = tuple(
        build_folded_layer(
            [[0] * len(layer.inputs)] * layer.outputs,
            [0] * layer.outputs,
            observer_taps=i < len(layout.layers) - 1,
            threshold_gaps=[[0] * 14] * layer.outputs
            if layer.output_max == 15
            else None,
        )
        for i, layer in enumerate(layout.layers)
    )
    assemble_stack(layers, tuple(wiring for wiring, _ in layout.handoffs))


def assemble_stack(
    layers: tuple[FoldedLayer, ...],
    wirings: tuple[dict[Position, str], ...],
    *,
    guard: InputGuard | None = None,
) -> mcschematic.MCSchematic:
    """Place sending and receiving layers at a fixed pitch along z."""
    blocks: dict[Position, str] = {}
    for i, layer in enumerate(layers):
        offset = i * LAYER_PITCH
        local = {
            (x, y, z + offset): layer.schematic.getBlockDataAt((x, y, z))
            for x, y, z in layer.schematic.getStructure().getBlockStates()
        }
        if i:
            for x, y, lever_z in layer.inputs:
                del local[x, y, lever_z + offset]
                del local[x, y, offset + 2]
            for x, y, _ in layer.inputs[1::2]:
                del local[x, y, offset + 4]
                del local[x - 1, y, offset + 4]
        if i == 0 and guard is not None:
            if len(guard.ports) != len(layer.inputs):
                raise ValueError("input guard width differs from the first layer")
            # Standing guard torches replace the lower course. Keep the
            # upper wall torches and their supports, as in the supplied neuron.
            for x, y, lever_z in layer.inputs:
                z = 2 if x % 2 == 0 else 4
                for pos in ((x, y, lever_z), (x, y, z), (x ^ 1, y, z)):
                    del local[pos]
            for pos, state in guard.blocks.items():
                if local.setdefault(pos, state) != state:
                    raise ValueError(f"input guard overlaps the first layer at {pos}")
        overlap = local.keys() & blocks.keys()
        if overlap:
            raise ValueError(f"folded layers overlap at {min(overlap)}")
        blocks.update(local)

    for i, wiring in enumerate(wirings):
        offset = i * LAYER_PITCH
        tap_z = layers[i].outputs[0][2]
        for (x, y, z), state in wiring.items():
            pos = (x, y, z + offset)
            if pos in blocks:
                raise ValueError(f"ordered handoff overlaps a folded layer at {pos}")
            if "copper_bulb" in state and z in (tap_z + 1, tap_z + 2):
                rail_z = tap_z if z == tap_z + 1 else LAYER_PITCH
                if blocks.get((x, y, rail_z + offset)) == GRAY:
                    raise ValueError(f"bulb faces a subtraction-rail support at {pos}")
            blocks[pos] = state

    schematic = mcschematic.MCSchematic()
    for pos, block in blocks.items():
        schematic.setBlock(pos, block)
    return schematic
