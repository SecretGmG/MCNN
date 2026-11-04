"""Canonical sparse hardware-validation network and expected traces."""

from __future__ import annotations

from typing import Any

import torch

from .minecraft_network import (
    MAX_ENCODED_VALUE,
    MinecraftLayer,
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
    barrel_shifter_schedule,
    physical_order_logical_indices,
)
from .ram import (
    StackedRamProgram,
    compile_network_stacked_ram,
    pack_weight_byte,
    physical_weight_stream,
)


WEIGHT_CYCLES = (8, 6, 7)
THRESHOLDS_BY_LAYER = (
    ((1,), (2,), (3,)),
    ((2,), (3,), (4,)),
    ((1, 3), (2, 5), (3, 7)),
)
PRIMARY_INPUT = tuple(range(1, 13))
PRIMARY_TARGETS = (
    (0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2),
    (2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1),
    (0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3),
)
THREE_SLICE_DEBUG_ASSIGNMENTS = (
    (0, 12, 11),
    (1, 1, 10),
    (2, 3, 9),
    (3, 5, 8),
    (4, 7, 7),
    (5, 9, 6),
    (6, 11, 5),
    (7, 0, 4),
    (8, 2, 3),
    (9, 4, 2),
    (10, 6, 1),
    (11, 8, 0),
)
THREE_SLICE_SECOND_LAYER_ASSIGNMENTS = (
    (0, 2, 10),
    (1, 5, 8),
    (2, 8, 6),
    (3, 11, 4),
    (4, 1, 2),
    (5, 4, 0),
    (6, 7, 11),
    (7, 10, 9),
    (8, 0, 7),
    (9, 3, 5),
    (10, 6, 3),
    (11, 9, 1),
)


def _target_residual(target: int, thresholds: tuple[int, ...]) -> int:
    if target == 0:
        return 0
    if target == 1:
        return 1
    return thresholds[target - 2] + 1


@torch.no_grad()
def _configure_layer(
    layer: MinecraftLayer,
    inputs: tuple[int, ...],
    targets: tuple[int, ...],
    thresholds_by_slice: tuple[tuple[int, ...], ...],
    *,
    layer_index: int,
) -> None:
    schedule = barrel_shifter_schedule(
        layer.input_size,
        layer.output_size,
        layer.weight_cycles,
        phase_cycles=layer.shifter_phase_cycles,
    )
    weights = torch.zeros_like(layer.weight)
    biases = torch.zeros_like(layer.bias)
    for output_index, target in enumerate(targets):
        start = (2 * output_index + layer_index) % layer.weight_cycles
        cycles = []
        for offset in range(layer.weight_cycles):
            cycle = (start + offset) % layer.weight_cycles
            if int(schedule[output_index, cycle]) >= 0:
                cycles.append(cycle)
        if len(cycles) < 2:
            raise RuntimeError("fixture requires two reachable inputs per neuron")

        sources = [int(schedule[output_index, cycle]) for cycle in cycles[:2]]
        first_sign = 1 if (output_index + layer_index) % 2 == 0 else -1
        weights[output_index, sources[0]] = first_sign
        weights[output_index, sources[1]] = -first_sign
        signed_sum = sum(
            int(weights[output_index, source]) * inputs[source]
            for source in sources
        )
        thresholds = thresholds_by_slice[output_index % (layer.output_size // 4)]
        biases[output_index] = signed_sum - _target_residual(target, thresholds)

    layer.weight.copy_(weights)
    layer.bias.copy_(biases)
    slice_count = layer.output_size // 4
    layer.threshold.copy_(
        torch.tensor(
            [
                thresholds_by_slice[output % slice_count]
                for output in range(layer.output_size)
            ],
            dtype=torch.float32,
        )
    )


def build_validation_network() -> MinecraftNetwork:
    """Build the sparse 12x12x12x12 hardware integration fixture."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=12,
            layers=tuple(
                MinecraftLayerConfig(
                    output_size=12,
                    weight_cycles=cycles,
                    activation_steps=(2 if index < 2 else 3),
                )
                for index, cycles in enumerate(WEIGHT_CYCLES)
            ),
        )
    )
    inputs = PRIMARY_INPUT
    for index, layer in enumerate(network.layers):
        _configure_layer(
            layer,
            inputs,
            PRIMARY_TARGETS[index],
            THRESHOLDS_BY_LAYER[index],
            layer_index=index,
        )
        inputs = PRIMARY_TARGETS[index]
    return network.project_().eval()


def validation_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_validation_network())


@torch.no_grad()
def build_three_slice_single_layer_debug() -> MinecraftNetwork:
    """Build a dense 12-to-12 permutation probe over the circulating bubble."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=12,
            layers=(
                MinecraftLayerConfig(
                    output_size=12,
                    weight_cycles=13,
                    activation_steps=15,
                ),
            ),
        )
    )
    layer = network.layers[0]
    schedule = barrel_shifter_schedule(
        12, 12, 13, phase_cycles=layer.shifter_phase_cycles
    )
    layer.weight.zero_()
    for output, cycle, source in THREE_SLICE_DEBUG_ASSIGNMENTS:
        if int(schedule[output, cycle]) != source:
            raise RuntimeError("three-slice debug assignment does not match schedule")
        layer.weight[output, source] = 1
    layer.bias.zero_()
    layer.threshold.copy_(torch.arange(1, 15).expand(12, -1))
    return network.project_().eval()


def three_slice_single_layer_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_three_slice_single_layer_debug())


@torch.no_grad()
def build_three_slice_two_layer_debug() -> MinecraftNetwork:
    """Build a 12-to-12-to-12 permutation test for the layer handoff."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=12,
            layers=(
                MinecraftLayerConfig(12, 13, activation_steps=15),
                MinecraftLayerConfig(12, 13, activation_steps=15),
            ),
        )
    )
    assignments_by_layer = (
        THREE_SLICE_DEBUG_ASSIGNMENTS,
        THREE_SLICE_SECOND_LAYER_ASSIGNMENTS,
    )
    for layer, assignments in zip(network.layers, assignments_by_layer, strict=True):
        schedule = barrel_shifter_schedule(
            12, 12, 13, phase_cycles=layer.shifter_phase_cycles
        )
        layer.weight.zero_()
        for output, cycle, source in assignments:
            if int(schedule[output, cycle]) != source:
                raise RuntimeError("two-layer debug assignment does not match schedule")
            layer.weight[output, source] = 1
        layer.bias.zero_()
        layer.threshold.copy_(torch.arange(1, 15).expand(12, -1))
    return network.project_().eval()


def three_slice_two_layer_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_three_slice_two_layer_debug())


@torch.no_grad()
def build_three_slice_sparse_debug() -> MinecraftNetwork:
    """Build a sparse two-layer test with different activation ranges."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=12,
            layers=(
                MinecraftLayerConfig(12, 4, activation_steps=3),
                MinecraftLayerConfig(12, 5, activation_steps=5),
            ),
        )
    )
    first, second = network.layers
    first_schedule = barrel_shifter_schedule(
        12, 12, 4, phase_cycles=first.shifter_phase_cycles
    )
    first.weight.zero_()
    for output in range(12):
        cycle = output % 4
        source = int(first_schedule[output, cycle])
        if source < 0:
            raise RuntimeError("first sparse assignment selected the bubble")
        first.weight[output, source] = 1
    first.bias.zero_()
    first.threshold.copy_(torch.tensor([1, 2]).expand(12, -1))

    second_schedule = barrel_shifter_schedule(
        12, 12, 5, phase_cycles=second.shifter_phase_cycles
    )
    second.weight.zero_()
    for output in range(12):
        valid_cycles = []
        for offset in range(5):
            cycle = (output + offset) % 5
            if int(second_schedule[output, cycle]) >= 0:
                valid_cycles.append(cycle)
        for cycle in valid_cycles[:2]:
            second.weight[output, int(second_schedule[output, cycle])] = 1
    second.bias.zero_()
    second.threshold.copy_(torch.tensor([1, 2, 3, 4]).expand(12, -1))
    return network.project_().eval()


def three_slice_sparse_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_three_slice_sparse_debug())


FOUR_LAYER_PHYSICAL_INPUT = (0, 1, 2, 3, 3, 2, 1, 0, 1, 3, 0, 2)
FOUR_LAYER_PHYSICAL_TARGETS = (
    (0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3, 0),
    (4, 3, 2, 1, 0, 1, 2, 3, 4, 0, 2, 1),
    (2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 2),
    (0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4),
)
FOUR_LAYER_WEIGHT_CYCLES = (4, 5, 3, 4)
FOUR_LAYER_ACTIVATION_STEPS = (3, 4, 2, 4)
FINAL_HANDOFF_ASSIGNMENTS = (
    (2, 0, 1),
    (5, 1, 3),
    (8, 2, 5),
    (11, 3, 7),
)


@torch.no_grad()
def build_three_slice_four_layer_debug() -> MinecraftNetwork:
    """Build a sparse four-layer test ending in the lowest physical slice."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=12,
            layers=tuple(
                MinecraftLayerConfig(
                    output_size=12,
                    weight_cycles=weight_cycles,
                    activation_steps=activation_steps,
                )
                for weight_cycles, activation_steps in zip(
                    FOUR_LAYER_WEIGHT_CYCLES,
                    FOUR_LAYER_ACTIVATION_STEPS,
                    strict=True,
                )
            ),
        )
    )
    thresholds_by_layer = (
        ((1, 2),) * 3,
        ((1, 2, 3),) * 3,
        ((1,),) * 3,
        ((1, 2, 3),) * 3,
    )
    logical_values = tuple(_logical_values(list(FOUR_LAYER_PHYSICAL_INPUT)))
    for layer_index, (layer, physical_targets, thresholds) in enumerate(
        zip(
            network.layers,
            FOUR_LAYER_PHYSICAL_TARGETS,
            thresholds_by_layer,
            strict=True,
        )
    ):
        logical_targets = tuple(_logical_values(list(physical_targets)))
        _configure_layer(
            layer,
            logical_values,
            logical_targets,
            thresholds,
            layer_index=layer_index,
        )
        logical_values = logical_targets

    # Physical slice three contains logical neurons 2, 5, 8, and 11. The two
    # upper slices remain present in hardware but are forced permanently off.
    final_layer = network.layers[-1]
    lowest_slice = set(physical_order_logical_indices(12)[-4:].tolist())
    for output in range(12):
        if output not in lowest_slice:
            final_layer.weight[output].zero_()
            final_layer.bias[output] = MAX_ENCODED_VALUE
    return network.project_().eval()


def three_slice_four_layer_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_three_slice_four_layer_debug())


@torch.no_grad()
def _build_three_slice_final_handoff_debug(
    *, pad_third_activation: bool
) -> MinecraftNetwork:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=12,
            layers=(
                MinecraftLayerConfig(12, 4, activation_steps=3),
                MinecraftLayerConfig(12, 5, activation_steps=4),
                MinecraftLayerConfig(
                    12,
                    3,
                    activation_steps=3 if pad_third_activation else 2,
                ),
                MinecraftLayerConfig(12, 4, activation_steps=2),
            ),
        )
    )
    thresholds_by_layer = (
        ((1, 2),) * 3,
        ((1, 2, 3),) * 3,
        ((1, 512) if pad_third_activation else (1,),) * 3,
    )
    logical_values = tuple(_logical_values(list(FOUR_LAYER_PHYSICAL_INPUT)))
    for layer_index, (layer, physical_targets, thresholds) in enumerate(
        zip(
            network.layers[:3],
            FOUR_LAYER_PHYSICAL_TARGETS[:3],
            thresholds_by_layer,
            strict=True,
        )
    ):
        logical_targets = tuple(_logical_values(list(physical_targets)))
        _configure_layer(
            layer,
            logical_values,
            logical_targets,
            thresholds,
            layer_index=layer_index,
        )
        logical_values = logical_targets

    final_layer = network.layers[-1]
    schedule = barrel_shifter_schedule(
        12, 12, 4, phase_cycles=final_layer.shifter_phase_cycles
    )
    final_layer.weight.zero_()
    final_layer.bias.fill_(MAX_ENCODED_VALUE)
    final_layer.threshold.fill_(1)
    for output, cycle, source in FINAL_HANDOFF_ASSIGNMENTS:
        if int(schedule[output, cycle]) != source:
            raise RuntimeError("final handoff assignment does not match schedule")
        final_layer.weight[output, source] = 1
        final_layer.bias[output] = 0
    return network.project_().eval()


def build_three_slice_final_handoff_debug() -> MinecraftNetwork:
    """Isolate the final handoff with one positive marker per weight cycle."""
    return _build_three_slice_final_handoff_debug(pad_third_activation=False)


def build_three_slice_padded_handoff_debug() -> MinecraftNetwork:
    """Repeat the handoff probe after padding layer-three activation by 8 RT."""
    return _build_three_slice_final_handoff_debug(pad_third_activation=True)


def three_slice_final_handoff_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_three_slice_final_handoff_debug())


def three_slice_padded_handoff_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_three_slice_padded_handoff_debug())


@torch.no_grad()
def build_single_slice_binary_activation_debug() -> MinecraftNetwork:
    """Build an intentionally unpadded binary 4-to-4 identity layer."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=4,
            layers=(MinecraftLayerConfig(4, 5, activation_steps=1),),
        )
    )
    layer = network.layers[0]
    schedule = barrel_shifter_schedule(
        4, 4, 5, phase_cycles=layer.shifter_phase_cycles
    )
    layer.weight.zero_()
    for output in range(4):
        cycle = next(
            cycle
            for cycle in range(layer.weight_cycles)
            if int(schedule[output, cycle]) == output
        )
        layer.weight[output, output] = 1
    layer.bias.zero_()
    return network.project_().eval()


def single_slice_binary_activation_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_single_slice_binary_activation_debug())


@torch.no_grad()
def build_single_slice_multilayer_binary_debug() -> MinecraftNetwork:
    """Build a three-layer binary logic test over one physical slice."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=4,
            layers=tuple(
                MinecraftLayerConfig(4, 5, activation_steps=1)
                for _ in range(3)
            ),
        )
    )
    first, second, third = network.layers

    first.weight.zero_()
    first.weight.copy_(torch.eye(4))
    first.bias.zero_()

    # [x1, not x2, x3, not x0]
    second.weight.zero_()
    second.weight[0, 1] = 1
    second.weight[1, 2] = -1
    second.weight[2, 3] = 1
    second.weight[3, 0] = -1
    second.bias.copy_(torch.tensor([0, -1, 0, -1]))

    # [y0 or y1, y1 and y2, nor(y2, y3), y3]
    third.weight.zero_()
    third.weight[0, 0:2] = 1
    third.weight[1, 1:3] = 1
    third.weight[2, 2:4] = -1
    third.weight[3, 3] = 1
    third.bias.copy_(torch.tensor([0, 1, -1, 0]))
    return network.project_().eval()


def single_slice_multilayer_binary_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_single_slice_multilayer_binary_debug())


TWO_SLICE_EXTREMES_INPUT = (15,) * 8
TWO_SLICE_EXTREMES_TARGETS = (
    (0, 1, 2, 3, 4, 5, 14, 15),
    (1, 0, 1, 0, 1, 0, 1, 0),
    (0, 1, 2, 0, 1, 2, 1, 2),
)


@torch.no_grad()
def build_two_slice_extremes_debug() -> MinecraftNetwork:
    """Exercise extreme activation ranges, widths, and signed biases."""
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=8,
            layers=(
                MinecraftLayerConfig(8, 9, activation_steps=15),
                MinecraftLayerConfig(8, 1, activation_steps=1),
                MinecraftLayerConfig(8, 5, activation_steps=2),
            ),
        )
    )
    first, second, third = network.layers

    first.weight.zero_()
    first.weight[:4].fill_(1)
    first.weight[4:].fill_(-1)
    first.bias.copy_(
        torch.tensor([120, 119, 118, 117, -124, -125, -134, -135])
    )
    first.threshold.copy_(torch.arange(1, 15).expand(8, -1))

    second_schedule = barrel_shifter_schedule(
        8, 8, 1, phase_cycles=second.shifter_phase_cycles
    )
    second.weight.zero_()
    second.bias.zero_()
    for output, target in enumerate(TWO_SLICE_EXTREMES_TARGETS[1]):
        source = int(second_schedule[output, 0])
        if source < 0:
            second.bias[output] = -1 if target else 0
            continue
        sign = 1 if output % 2 == 0 else -1
        second.weight[output, source] = sign
        signed_sum = sign * TWO_SLICE_EXTREMES_TARGETS[0][source]
        second.bias[output] = signed_sum - target

    _configure_layer(
        third,
        TWO_SLICE_EXTREMES_TARGETS[1],
        TWO_SLICE_EXTREMES_TARGETS[2],
        ((1,), (1,)),
        layer_index=2,
    )
    return network.project_().eval()


def two_slice_extremes_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_two_slice_extremes_debug())


def _trace(network: MinecraftNetwork, inputs: list[int]) -> dict[str, Any]:
    values = torch.tensor([inputs], dtype=torch.float32)
    stages = []
    for index, layer in enumerate(network.layers):
        weight = layer.discrete_weight()
        signed_sums = values @ weight.T
        bias = layer.encoded_bias(rounded=True)
        buffers = (signed_sums - bias).clamp_min(0)
        values = layer(values, mode="exact")
        stages.append(
            {
                "layer": index,
                "signed_sums": signed_sums[0].to(torch.int16).tolist(),
                "buffers_after_bias": buffers[0].to(torch.int16).tolist(),
                "outputs": values[0].to(torch.int16).tolist(),
            }
        )
    return {
        "inputs": inputs,
        "stages": stages,
        "expected_outputs": values[0].to(torch.int16).tolist(),
    }


def validation_manifest() -> dict[str, Any]:
    network = build_validation_network()
    program = compile_network_stacked_ram(network)
    layers = []
    for index, layer in enumerate(network.layers):
        weight = layer.discrete_weight().to(torch.int16)
        stream, schedule = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        physical_order = physical_order_logical_indices(layer.output_size)
        lane_bytes = [
            [
                pack_weight_byte(
                    stream[physical_order[start : start + 4], cycle].tolist()
                )
                for cycle in range(stream.shape[1])
            ]
            for start in range(0, layer.output_size, 4)
        ]
        layers.append(
            {
                "index": index,
                "input_phase_cycles": layer.shifter_phase_cycles,
                "weight_cycles": layer.weight_cycles,
                "dense_weight_cycles": layer.input_size + 1,
                "output_range": [0, layer.activation_steps],
                "decision_boundaries_by_logical_neuron": [
                    [0, *row]
                    for row in layer.ordered_post_bias_thresholds(
                        rounded=True
                    ).to(torch.int16).tolist()
                ],
                "weights": weight.tolist(),
                "logical_biases": layer.encoded_bias(rounded=True)
                .to(torch.int16)
                .tolist(),
                "source_schedule": schedule.tolist(),
                "lane_weight_bytes_hex": [
                    [f"0x{value:02X}" for value in lane]
                    for lane in lane_bytes
                ],
            }
        )

    vectors = {
        "all_zero": [0] * 12,
        "ascending": list(PRIMARY_INPUT),
        "descending": list(reversed(PRIMARY_INPUT)),
        "all_max": [15] * 12,
    }
    traces = []
    for name, inputs in vectors.items():
        trace = _trace(network, inputs)
        trace["name"] = name
        traces.append(trace)

    timing = network.timing(include_output_handoff=True)
    if program.duration_rt != timing["first_result_redstone_ticks"]:
        raise RuntimeError("fixture ROM and network timing disagree")
    return {
        "name": "sparse_three_slice_12x12x12x12",
        "description": (
            "Three sparse weight layers over three four-neuron slices, with "
            "slice-specific activation thresholds."
        ),
        "config": network.config.to_dict(),
        "layers": layers,
        "primary_targets": [list(values) for values in PRIMARY_TARGETS],
        "test_vectors": traces,
        "physicality": network.physicality(),
        "timing": timing,
        "program": program.to_dict(),
    }


def three_slice_single_layer_manifest() -> dict[str, Any]:
    network = build_three_slice_single_layer_debug()
    layer = network.layers[0]
    weight = layer.discrete_weight().to(torch.int16)
    stream, schedule = physical_weight_stream(
        weight,
        layer.weight_cycles,
        phase_cycles=layer.shifter_phase_cycles,
    )
    physical_order = physical_order_logical_indices(layer.output_size)
    lane_bytes = [
        [
            pack_weight_byte(
                stream[physical_order[start : start + 4], cycle].tolist()
            )
            for cycle in range(stream.shape[1])
        ]
        for start in range(0, layer.output_size, 4)
    ]
    vectors = {
        "all_zero": [0] * 12,
        "ascending": list(range(1, 13)),
        "descending": list(range(12, 0, -1)),
        "one_hot_upper": [15] + [0] * 11,
        "one_hot_middle": [0] * 4 + [15] + [0] * 7,
        "one_hot_lower": [0] * 8 + [15] + [0] * 3,
        "all_max": [15] * 12,
    }
    traces = []
    for name, inputs in vectors.items():
        trace = _trace(network, inputs)
        trace["name"] = name
        traces.append(trace)
    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "three_slice_single_layer_12x12",
        "description": (
            "A dense one-layer permutation probe. Cycles 1 through 12 each "
            "contain one positive connection, all inputs are used exactly "
            "once, and no connection is placed on the circulating bubble."
        ),
        "config": network.config.to_dict(),
        "assignments": [
            {
                "output": output,
                "cycle": cycle,
                "source": source,
            }
            for output, cycle, source in THREE_SLICE_DEBUG_ASSIGNMENTS
        ],
        "source_schedule": schedule.tolist(),
        "weights": weight.tolist(),
        "logical_biases": [0] * 12,
        "decision_boundaries_by_logical_neuron": [list(range(15))] * 12,
        "lane_weight_bytes_hex": [
            [f"0x{value:02X}" for value in lane] for lane in lane_bytes
        ],
        "test_vectors": traces,
        "timing": timing,
        "program": program.to_dict(),
    }


def _physical_values(logical_values: list[int]) -> list[int]:
    order = physical_order_logical_indices(len(logical_values)).tolist()
    return [logical_values[index] for index in order]


def _logical_values(physical_values: list[int]) -> list[int]:
    order = physical_order_logical_indices(len(physical_values)).tolist()
    logical = [0] * len(physical_values)
    for physical_index, logical_index in enumerate(order):
        logical[logical_index] = physical_values[physical_index]
    return logical


def three_slice_two_layer_manifest() -> dict[str, Any]:
    network = build_three_slice_two_layer_debug()
    assignments_by_layer = (
        THREE_SLICE_DEBUG_ASSIGNMENTS,
        THREE_SLICE_SECOND_LAYER_ASSIGNMENTS,
    )
    layers = []
    physical_order = physical_order_logical_indices(12)
    for index, (layer, assignments) in enumerate(
        zip(network.layers, assignments_by_layer, strict=True)
    ):
        weight = layer.discrete_weight().to(torch.int16)
        stream, schedule = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        lane_bytes = [
            [
                pack_weight_byte(
                    stream[physical_order[start : start + 4], cycle].tolist()
                )
                for cycle in range(stream.shape[1])
            ]
            for start in range(0, 12, 4)
        ]
        layers.append(
            {
                "index": index,
                "input_phase_cycles": layer.shifter_phase_cycles,
                "assignments": [
                    {"output": output, "cycle": cycle, "source": source}
                    for output, cycle, source in assignments
                ],
                "source_schedule": schedule.tolist(),
                "lane_weight_bytes_hex": [
                    [f"0x{value:02X}" for value in lane] for lane in lane_bytes
                ],
            }
        )

    physical_input = list(range(1, 13))
    logical_input = _logical_values(physical_input)
    physical_trace = _trace(network, logical_input)
    physical_stages = [
        {
            "layer": stage["layer"],
            "buffers_after_bias": _physical_values(stage["buffers_after_bias"]),
            "outputs": _physical_values(stage["outputs"]),
        }
        for stage in physical_trace["stages"]
    ]
    traces = []
    for name, inputs in {
        "all_zero": [0] * 12,
        "logical_ascending": list(range(1, 13)),
        "all_max": [15] * 12,
    }.items():
        trace = _trace(network, inputs)
        trace["name"] = name
        traces.append(trace)

    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "three_slice_two_layer_12x12x12",
        "description": (
            "Two distinct dense permutation layers validating the three-slice "
            "activation handoff and phase-one second-layer input schedule."
        ),
        "config": network.config.to_dict(),
        "layers": layers,
        "logical_test_vectors": traces,
        "physical_ascending_test": {
            "inputs": physical_input,
            "logical_inputs": logical_input,
            "stages": physical_stages,
            "expected_outputs": physical_stages[-1]["outputs"],
        },
        "timing": timing,
        "program": program.to_dict(),
    }


def three_slice_sparse_manifest() -> dict[str, Any]:
    network = build_three_slice_sparse_debug()
    physical_order = physical_order_logical_indices(12)
    layers = []
    for index, layer in enumerate(network.layers):
        weight = layer.discrete_weight().to(torch.int16)
        stream, schedule = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        lane_bytes = [
            [
                pack_weight_byte(
                    stream[physical_order[start : start + 4], cycle].tolist()
                )
                for cycle in range(stream.shape[1])
            ]
            for start in range(0, 12, 4)
        ]
        assignments = []
        for output in range(12):
            for cycle in range(layer.weight_cycles):
                if int(stream[output, cycle]) != 0:
                    assignments.append(
                        {
                            "output": output,
                            "cycle": cycle,
                            "source": int(schedule[output, cycle]),
                            "weight": int(stream[output, cycle]),
                        }
                    )
        layers.append(
            {
                "index": index,
                "input_phase_cycles": layer.shifter_phase_cycles,
                "weight_cycles": layer.weight_cycles,
                "output_range": [0, layer.activation_steps],
                "assignments": assignments,
                "source_schedule": schedule.tolist(),
                "lane_weight_bytes_hex": [
                    [f"0x{value:02X}" for value in lane] for lane in lane_bytes
                ],
                "thresholds_by_logical_neuron": [
                    [0, *row]
                    for row in layer.ordered_post_bias_thresholds(
                        rounded=True
                    ).to(torch.int16).tolist()
                ],
            }
        )

    physical_input = [0, 1, 2, 3, 3, 2, 1, 0, 1, 3, 0, 2]
    logical_input = _logical_values(physical_input)
    trace = _trace(network, logical_input)
    physical_stages = [
        {
            "layer": stage["layer"],
            "buffers_after_bias": _physical_values(stage["buffers_after_bias"]),
            "outputs": _physical_values(stage["outputs"]),
        }
        for stage in trace["stages"]
    ]
    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "three_slice_sparse_12x12x12",
        "description": (
            "A four-cycle 0..3 layer followed by a five-cycle 0..5 layer, "
            "with two sparse positive connections per second-layer neuron."
        ),
        "config": network.config.to_dict(),
        "layers": layers,
        "physical_test": {
            "inputs": physical_input,
            "logical_inputs": logical_input,
            "stages": physical_stages,
            "expected_outputs": physical_stages[-1]["outputs"],
        },
        "timing": timing,
        "program": program.to_dict(),
    }


def three_slice_four_layer_manifest() -> dict[str, Any]:
    network = build_three_slice_four_layer_debug()
    physical_order = physical_order_logical_indices(12)
    layers = []
    for index, layer in enumerate(network.layers):
        weight = layer.discrete_weight().to(torch.int16)
        stream, schedule = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        assignments = []
        for output in range(12):
            for cycle in range(layer.weight_cycles):
                value = int(stream[output, cycle])
                if value:
                    assignments.append(
                        {
                            "output": output,
                            "cycle": cycle,
                            "source": int(schedule[output, cycle]),
                            "weight": value,
                        }
                    )
        lane_bytes = [
            [
                pack_weight_byte(
                    stream[physical_order[start : start + 4], cycle].tolist()
                )
                for cycle in range(stream.shape[1])
            ]
            for start in range(0, 12, 4)
        ]
        layers.append(
            {
                "index": index,
                "input_phase_cycles": layer.shifter_phase_cycles,
                "weight_cycles": layer.weight_cycles,
                "output_range": [0, layer.activation_steps],
                "assignments": assignments,
                "weights": weight.tolist(),
                "logical_biases": layer.encoded_bias(rounded=True)
                .to(torch.int16)
                .tolist(),
                "source_schedule": schedule.tolist(),
                "lane_weight_bytes_hex": [
                    [f"0x{value:02X}" for value in lane] for lane in lane_bytes
                ],
                "thresholds_by_logical_neuron": [
                    [0, *row]
                    for row in layer.ordered_post_bias_thresholds(
                        rounded=True
                    ).to(torch.int16).tolist()
                ],
            }
        )

    logical_input = _logical_values(list(FOUR_LAYER_PHYSICAL_INPUT))
    trace = _trace(network, logical_input)
    physical_stages = [
        {
            "layer": stage["layer"],
            "signed_sums": _physical_values(stage["signed_sums"]),
            "buffers_after_bias": _physical_values(stage["buffers_after_bias"]),
            "outputs": _physical_values(stage["outputs"]),
        }
        for stage in trace["stages"]
    ]
    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "three_slice_four_layer_sparse_compression",
        "description": (
            "Four sparse layers over three physical slices. The final layer "
            "forces the upper two slices off and emits four values only in "
            "the lowest physical slice."
        ),
        "config": network.config.to_dict(),
        "layers": layers,
        "lowest_output_slice": {
            "physical_indices": [8, 9, 10, 11],
            "logical_indices": physical_order[-4:].tolist(),
        },
        "physical_test": {
            "inputs": list(FOUR_LAYER_PHYSICAL_INPUT),
            "logical_inputs": logical_input,
            "stages": physical_stages,
            "expected_outputs": physical_stages[-1]["outputs"],
        },
        "timing": timing,
        "physicality": network.physicality(),
        "program": program.to_dict(),
    }


def _three_slice_handoff_manifest(
    network: MinecraftNetwork, *, name: str, description: str
) -> dict[str, Any]:
    final_layer = network.layers[-1]
    weight = final_layer.discrete_weight().to(torch.int16)
    stream, schedule = physical_weight_stream(
        weight,
        final_layer.weight_cycles,
        phase_cycles=final_layer.shifter_phase_cycles,
    )
    physical_order = physical_order_logical_indices(12)
    lane_bytes = [
        [
            pack_weight_byte(
                stream[physical_order[start : start + 4], cycle].tolist()
            )
            for cycle in range(stream.shape[1])
        ]
        for start in range(0, 12, 4)
    ]

    logical_input = _logical_values(list(FOUR_LAYER_PHYSICAL_INPUT))
    trace = _trace(network, logical_input)
    physical_stages = [
        {
            "layer": stage["layer"],
            "signed_sums": _physical_values(stage["signed_sums"]),
            "buffers_after_bias": _physical_values(stage["buffers_after_bias"]),
            "outputs": _physical_values(stage["outputs"]),
        }
        for stage in trace["stages"]
    ]

    values = torch.tensor(
        _logical_values(list(FOUR_LAYER_PHYSICAL_TARGETS[2])), dtype=torch.int16
    )
    cumulative = torch.zeros(12, dtype=torch.int16)
    accumulator_progression = []
    for cycle in range(final_layer.weight_cycles):
        sources = schedule[:, cycle]
        valid = sources >= 0
        contribution = torch.zeros(12, dtype=torch.int16)
        contribution[valid] = (
            stream[valid, cycle] * values[sources[valid]]
        )
        cumulative += contribution
        signed = _physical_values(cumulative.tolist())
        accumulator_progression.append(
            {
                "cycle": cycle,
                "signed_values": signed,
                "encoded_buffers": [512 + value for value in signed],
            }
        )

    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": name,
        "description": description,
        "config": network.config.to_dict(),
        "final_layer": {
            "input_phase_cycles": final_layer.shifter_phase_cycles,
            "weight_cycles": final_layer.weight_cycles,
            "output_range": [0, final_layer.activation_steps],
            "assignments": [
                {"output": output, "cycle": cycle, "source": source}
                for output, cycle, source in FINAL_HANDOFF_ASSIGNMENTS
            ],
            "source_schedule": schedule.tolist(),
            "lane_weight_bytes_hex": [
                [f"0x{value:02X}" for value in lane] for lane in lane_bytes
            ],
            "physical_biases": _physical_values(
                final_layer.encoded_bias(rounded=True).to(torch.int16).tolist()
            ),
            "accumulator_progression": accumulator_progression,
        },
        "physical_test": {
            "inputs": list(FOUR_LAYER_PHYSICAL_INPUT),
            "logical_inputs": logical_input,
            "stages": physical_stages,
            "expected_outputs": physical_stages[-1]["outputs"],
        },
        "timing": timing,
        "physicality": network.physicality(),
        "program": program.to_dict(),
    }


def three_slice_final_handoff_manifest() -> dict[str, Any]:
    return _three_slice_handoff_manifest(
        build_three_slice_final_handoff_debug(),
        name="three_slice_final_handoff_walking_one",
        description=(
            "Layers one through three match the four-layer fixture. The final "
            "full-width layer places one positive weight in each successive "
            "cycle and emits only in the lowest physical slice."
        ),
    )


def three_slice_padded_handoff_manifest() -> dict[str, Any]:
    manifest = _three_slice_handoff_manifest(
        build_three_slice_padded_handoff_debug(),
        name="three_slice_padded_handoff_walking_one",
        description=(
            "The final-handoff walking-one probe with one unreachable layer-"
            "three threshold that extends activation by exactly 8 RT without "
            "changing its outputs."
        ),
    )
    manifest["controlled_change"] = {
        "layer": 2,
        "activation_steps": 3,
        "decision_boundaries": [0, 1, 512],
        "extra_subtraction": 511,
        "added_duration_rt": 8,
    }
    return manifest


def single_slice_binary_activation_manifest() -> dict[str, Any]:
    network = build_single_slice_binary_activation_debug()
    layer = network.layers[0]
    weight = layer.discrete_weight().to(torch.int16)
    stream, schedule = physical_weight_stream(
        weight,
        layer.weight_cycles,
        phase_cycles=layer.shifter_phase_cycles,
    )
    lane_bytes = [
        pack_weight_byte(stream[:, cycle].tolist())
        for cycle in range(stream.shape[1])
    ]
    vectors = {
        "all_zero": [0, 0, 0, 0],
        "alternating_low": [0, 15, 0, 15],
        "alternating_high": [15, 0, 15, 0],
        "all_max": [15, 15, 15, 15],
    }
    traces = []
    for name, inputs in vectors.items():
        trace = _trace(network, inputs)
        trace["name"] = name
        traces.append(trace)

    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "single_slice_binary_activation_race",
        "description": (
            "An intentionally unpadded binary 4-to-4 identity layer. It "
            "places ACTIVATION_END only 8 RT after ACTIVATION_START to expose "
            "the diagnosed minimum-duration control race."
        ),
        "config": network.config.to_dict(),
        "weights": weight.tolist(),
        "logical_biases": [0, 0, 0, 0],
        "source_schedule": schedule.tolist(),
        "lane_weight_bytes_hex": [f"0x{value:02X}" for value in lane_bytes],
        "activation": {
            "logical_output_range": [0, 1],
            "decision_boundaries": [[0]] * 4,
            "start_to_end_rt": 8,
            "diagnosed_safe_minimum_rt": 24,
            "intentionally_unpadded": True,
        },
        "test_vectors": traces,
        "timing": timing,
        "physicality": network.physicality(),
        "program": program.to_dict(),
    }


def single_slice_multilayer_binary_manifest() -> dict[str, Any]:
    network = build_single_slice_multilayer_binary_debug()
    layers = []
    for index, layer in enumerate(network.layers):
        weight = layer.discrete_weight().to(torch.int16)
        stream, schedule = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        layers.append(
            {
                "index": index,
                "input_phase_cycles": layer.shifter_phase_cycles,
                "weight_cycles": layer.weight_cycles,
                "weights": weight.tolist(),
                "logical_biases": layer.encoded_bias(rounded=True)
                .to(torch.int16)
                .tolist(),
                "source_schedule": schedule.tolist(),
                "lane_weight_bytes_hex": [
                    f"0x{pack_weight_byte(stream[:, cycle].tolist()):02X}"
                    for cycle in range(stream.shape[1])
                ],
                "activation_start_to_end_rt": 8,
            }
        )

    vectors = {
        "all_zero": [0, 0, 0, 0],
        "alternating_low": [0, 15, 0, 15],
        "alternating_high": [15, 0, 15, 0],
        "all_max": [15, 15, 15, 15],
        "ascending_nonzero": [0, 1, 2, 3],
    }
    traces = []
    for name, inputs in vectors.items():
        trace = _trace(network, inputs)
        trace["name"] = name
        traces.append(trace)

    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "single_slice_multilayer_binary_logic",
        "description": (
            "A three-layer binary network over one physical four-neuron "
            "slice. Every layer uses the intentionally short 8-RT activation "
            "window to validate the hardware control-path fix."
        ),
        "config": network.config.to_dict(),
        "layers": layers,
        "test_vectors": traces,
        "timing": timing,
        "physicality": network.physicality(),
        "program": program.to_dict(),
    }


def two_slice_extremes_manifest() -> dict[str, Any]:
    network = build_two_slice_extremes_debug()
    physical_order = physical_order_logical_indices(8)
    layers = []
    for index, layer in enumerate(network.layers):
        weight = layer.discrete_weight().to(torch.int16)
        stream, schedule = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        lane_bytes = [
            [
                pack_weight_byte(
                    stream[physical_order[start : start + 4], cycle].tolist()
                )
                for cycle in range(stream.shape[1])
            ]
            for start in range(0, 8, 4)
        ]
        assignments = []
        for output in range(8):
            for cycle in range(layer.weight_cycles):
                value = int(stream[output, cycle])
                if value:
                    assignments.append(
                        {
                            "output": output,
                            "cycle": cycle,
                            "source": int(schedule[output, cycle]),
                            "weight": value,
                        }
                    )
        layers.append(
            {
                "index": index,
                "input_phase_cycles": layer.shifter_phase_cycles,
                "weight_cycles": layer.weight_cycles,
                "dense_weight_cycles": 9,
                "output_range": [0, layer.activation_steps],
                "weights": weight.tolist(),
                "logical_biases": layer.encoded_bias(rounded=True)
                .to(torch.int16)
                .tolist(),
                "decision_boundaries_by_logical_neuron": [
                    [0, *row]
                    for row in layer.ordered_post_bias_thresholds(
                        rounded=True
                    ).to(torch.int16).tolist()
                ],
                "assignments": assignments,
                "source_schedule": schedule.tolist(),
                "lane_weight_bytes_hex": [
                    [f"0x{value:02X}" for value in lane] for lane in lane_bytes
                ],
            }
        )

    vectors = {
        "all_max_primary": list(TWO_SLICE_EXTREMES_INPUT),
        "all_zero": [0] * 8,
        "ascending": list(range(8)),
        "alternating": [0, 15] * 4,
    }
    traces = []
    for name, inputs in vectors.items():
        trace = _trace(network, inputs)
        trace["name"] = name
        trace["physical_stages"] = [
            {
                "layer": stage["layer"],
                "signed_sums": _physical_values(stage["signed_sums"]),
                "buffers_after_bias": _physical_values(
                    stage["buffers_after_bias"]
                ),
                "outputs": _physical_values(stage["outputs"]),
            }
            for stage in trace["stages"]
        ]
        traces.append(trace)

    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    return {
        "name": "two_slice_extreme_ranges_and_diagonals",
        "description": (
            "Three full-width layers over two physical slices: dense full-hex "
            "with large signed biases, one-cycle binary, and five-cycle "
            "ternary activation. Every stage is independently inspectable."
        ),
        "config": network.config.to_dict(),
        "physical_order_logical_indices": physical_order.tolist(),
        "layers": layers,
        "primary_logical_targets": [
            list(values) for values in TWO_SLICE_EXTREMES_TARGETS
        ],
        "test_vectors": traces,
        "timing": timing,
        "physicality": network.physicality(),
        "program": program.to_dict(),
    }
