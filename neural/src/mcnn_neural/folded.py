"""Compile a typed binary network against a folded hardware layout."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import mcschematic
from mcnn_binary.hardware import write_manifest, write_schematic
from mcnn_binary.v2 import build_folded_layer, build_input_guard, input_launch_phases
from mcnn_binary.v2.folded import PASTE_ORIGIN
from mcnn_binary.v2.input_screen import build_input_screen, screen_input_order
from mcnn_binary.v2.stack import LAYER_PITCH, StackLayout, assemble_stack, plan_stack

from .builder import BinaryAffine, MonotonicActivation, Network


def binary_stages(network: Network) -> list[tuple[BinaryAffine, MonotonicActivation]]:
    modules = network.modules
    if network.input.maximum != 1 or not modules or len(modules) % 2:
        raise ValueError("expected a binary input and affine/threshold module pairs")
    stages = []
    for affine, activation in zip(modules[::2], modules[1::2], strict=True):
        if not isinstance(affine, BinaryAffine) or not isinstance(activation, MonotonicActivation):
            # The modules are valid graph values, but this hardware cannot lower their sequence.
            raise ValueError("folded export requires affine/threshold module pairs")  # noqa: TRY004
        stages.append((affine, activation))
    if any(len(step.thresholds[0]) != 1 for _, step in stages[:-1]):
        raise ValueError("folded handoffs require binary hidden layers")
    return stages


def complement_inputs(network: Network) -> Network:
    """Encode logical x as physical 1-x, preserving every output exactly."""
    binary_stages(network)  # Validate the binary input and stage types.
    first = network.modules[0]
    converted = Network(network.input, name=network.name, metadata=network.metadata)
    converted.add(BinaryAffine(
        first.name,
        tuple(tuple(-w for w in row) for row in first.weights),
        tuple(b + sum(row) for row, b in zip(first.weights, first.bias, strict=True)),
    ))
    for module in network.modules[1:]:
        converted.add(module)
    return converted


def idle_low_network(network: Network) -> Network:
    """Convert an existing checkpoint to idle-low hidden bits without changing its scores."""
    stages = binary_stages(network)
    converted = Network(network.input, name=network.name, metadata=network.metadata)
    complemented: set[int] = set()
    for index, (affine, activation) in enumerate(stages):
        weights = [
            tuple(-w if column in complemented else w for column, w in enumerate(row))
            for row in affine.weights
        ]
        biases = [
            bias + sum(row[i] for i in complemented)
            for row, bias in zip(affine.weights, affine.bias, strict=True)
        ]
        complemented = set()
        if index < len(stages) - 1:
            for y, (bias, thresholds) in enumerate(zip(biases, activation.thresholds, strict=True)):
                if bias > thresholds[0]:
                    complemented.add(y)
                    weights[y] = tuple(-w for w in weights[y])
                    biases[y] = 2 * thresholds[0] + 1 - bias
        converted.add(BinaryAffine(affine.name, tuple(weights), tuple(biases)))
        converted.add(activation)
    return converted


def export_folded(
    network: Network,
    output: str | Path,
    *,
    layout: StackLayout | None = None,
    full_weight_range: bool = False,
    input_guard: bool = False,
    with_input_screen: bool = False,
    weights_only: bool = False,
) -> tuple[Path, Path]:
    if with_input_screen:
        # Unlit screen bulbs drive physical ones while running. Complement
        # input weights, then choose hidden polarities for the stopped guard's
        # physical-zero state. Both transformations preserve scores exactly.
        network = idle_low_network(complement_inputs(network))
    stages = binary_stages(network)
    widths = (network.input.width, *(len(affine.weights) for affine, _ in stages))
    output_max = len(stages[-1][1].thresholds[0])
    layout = layout or plan_stack(
        widths, output_max=output_max, full_weight_range=full_weight_range
    )
    if full_weight_range and not layout.layers[0].full_weight_range:
        raise ValueError("the supplied layout requires weights within ±15")
    if widths != layout.widths or output_max != layout.layers[-1].output_max:
        raise ValueError("network dimensions or output range differ from the folded plan")
    guard = build_input_guard(widths[0]) if input_guard or with_input_screen else None
    screen = None
    physical_inputs = [layer.inputs for layer in layout.layers]
    if with_input_screen:
        image = network.metadata.get("image")
        if (
            not isinstance(image, (list, tuple))
            or len(image) != 2
            or any(type(size) is not int or size < 1 for size in image)
        ):
            raise ValueError("input screen requires image metadata [rows, columns]")
        physical_inputs[0] = screen_input_order(*image)

    layers = []
    for i, ((affine, activation), layer) in enumerate(zip(stages, layout.layers, strict=True)):
        biases = [bias - t[0] for bias, t in zip(affine.bias, activation.thresholds, strict=True)]
        sending = i < len(stages) - 1
        if sending and any(bias > 0 for bias in biases):
            raise ValueError(f"hidden layer {i} must be idle-low; convert the checkpoint before export")
        if not layer.full_weight_range and any(abs(w) > 15 for row in affine.weights for w in row):
            raise ValueError(f"layer {i} exceeds ±15; use a full-weight-range layout")
        gaps = [tuple(b - a for a, b in pairwise(row)) for row in activation.thresholds]
        layers.append(build_folded_layer(
            [[row[j] for j in physical_inputs[i]] for row in affine.weights],
            biases,
            observer_taps=sending,
            threshold_gaps=gaps if layer.output_max == 15 else None,
        ))
    schematic = assemble_stack(
        tuple(layers), tuple(wiring for wiring, _ in layout.handoffs), guard=guard
    )
    if with_input_screen:
        screen = build_input_screen(
            *image, guard, bottom=max(18, widths[-1] + 2),
            surrounding_block=schematic.getBlockDataAt,
        )
        for pos, state in screen.blocks.items():
            if schematic.getBlockDataAt(pos) != "minecraft:air":
                raise ValueError(f"input screen overlaps the folded stack at {pos}")
            schematic.setBlock(pos, state)
    circuit_minimum, circuit_maximum = schematic.getStructure().getBounds()
    final_offset = (len(layers) - 1) * LAYER_PITCH
    if weights_only:
        schematic = mcschematic.MCSchematic()
        for i, layer in enumerate(layers):
            for x, y, z in layer.parameter_shelves:
                shelf = layer.schematic.getBlockDataAt((x, y, z))
                schematic.setBlock((x, y, z + i * LAYER_PITCH), shelf)

    path = write_schematic(schematic, output, paste_origin=PASTE_ORIGIN)
    structure = schematic.getStructure()
    low, high = structure.getBounds()

    def final_position(pos):
        x, y, z = pos
        return x, y, z + final_offset

    handoffs = []
    for i, (_, timing) in enumerate(layout.handoffs):
        def position(pos, offset=i * LAYER_PITCH):
            x, y, z = pos
            return x, y, z + offset

        handoffs.append({
            **timing,
            "lanes": [
                lane | {key: position(lane[key]) for key in ("source", "terminal_bulb", "tower_probe")}
                for lane in timing["lanes"]
            ],
        })

    return path, write_manifest(path, {
        "format": "mcnn.binary.folded_classifier.v2",
        "name": network.name,
        "metadata": network.metadata,
        "sizes": widths,
        "bounds": {"min": low, "max": high},
        "paste_origin": PASTE_ORIGIN,
        "paste_offset": tuple(a - b for a, b in zip(low, PASTE_ORIGIN, strict=True)),
        "weights_only": weights_only,
        **({"circuit_bounds": {"min": circuit_minimum, "max": circuit_maximum},
            "paste_command": "//paste -a"} if weights_only else {}),
        "placed_blocks": len(structure.getBlockStates()),
        "inputs": (
            [p.position for p in screen.pixels] if screen
            else [port.input_block for port in guard.ports] if guard else layers[0].inputs
        ),
        **({"input_screen": screen.manifest()} if screen else {}),
        **({"input_guard": guard.manifest()} if guard else {}),
        "input_launch_phases_rt": input_launch_phases(widths[0]),
        "physical_to_logical_inputs": physical_inputs,
        "physical_input_encoding": "1 - pixel" if screen else "binary input",
        "all_bulbs_initially_unlit": True,
        "handoffs": handoffs,
        "initial_state": (
            (("Start with blank pixels and all bulbs unlit" if screen else "Drive the rail input blocks high for logical zero")
             + " and the lever off. Turn the lever on to start; the controlled sampling clock starts propagating along the inputs. Allow all layers to settle, then reset handoff bulbs to unlit if paste updates disturbed them.")
            if guard else "All input levers off. Reset every handoff bulb to unlit after paste."
        ),
        "input_protocol": (
            "Turn the lever on to run, and off to stop. The stopped clock bus holds physical zero; allow the final zero sweep to propagate after stopping."
            if guard else "Launch inputs at the listed phases and hold each bit until it changes."
        ),
        "output_protocol": (
            "Read one analog strength (0–15) per output comparator."
            if output_max == 15 else "Read 0 or 15 at each binary output repeater."
        ),
        "outputs": [final_position(pos) for pos in layers[-1].outputs],
        "output_thresholds": stages[-1][1].thresholds,
        "output_taps": [[final_position(pos) for pos in row] for row in layers[-1].threshold_taps],
    })
