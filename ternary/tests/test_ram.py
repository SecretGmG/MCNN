from __future__ import annotations

import pytest
import torch

from mcnn.minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)
from mcnn.ram import (
    ACTIVATION_BARREL_OFFSET,
    BARREL_SIGNAL_OFFSET,
    WEIGHT_BARREL_OFFSET,
    RamOpcode,
    RamSegment,
    build_ram_schematic,
    build_stacked_ram_schematic,
    compile_network_ram,
    compile_network_stacked_ram,
    compile_segments,
    compile_stacked_segments,
    layer_segments,
    pack_weight_byte,
    threshold_subtractions,
)


def test_weight_byte_uses_positive_and_negative_planes() -> None:
    assert pack_weight_byte([1, -1, 0, 1]) == 0x49
    assert pack_weight_byte([0, 0, 0, 0]) == 0


def test_weight_barrel_stores_direct_unsigned_byte_with_rom_offset() -> None:
    for packed_byte in (0x00, 0x43, 0x28, 0x3C, 0xFF):
        event = compile_segments(
            [RamSegment(8, packed_byte, RamOpcode.WEIGHT)]
        ).events[0]
        green_bus = event.barrel_signal - BARREL_SIGNAL_OFFSET
        assert event.barrel_signal == packed_byte + WEIGHT_BARREL_OFFSET
        assert green_bus == packed_byte + BARREL_SIGNAL_OFFSET


def test_thresholds_become_subtraction_values() -> None:
    assert threshold_subtractions([0, 3, 3]) == [0, 3, 0]
    with pytest.raises(ValueError, match="nonnegative"):
        threshold_subtractions([-2, 0, 3])


def test_repeated_values_reuse_barrel_but_keep_weight_opcodes() -> None:
    program = compile_segments(
        [
            RamSegment(8, 42, RamOpcode.WEIGHT),
            RamSegment(8, 42, RamOpcode.WEIGHT),
            RamSegment(8, 42, RamOpcode.ACTIVATION_START),
            RamSegment(8, 1, RamOpcode.IDLE),
            RamSegment(8, 1, RamOpcode.IDLE),
            RamSegment(8, None, RamOpcode.ACTIVATION_END),
        ]
    )
    assert [event.opcode for event in program.events[:3]] == [
        RamOpcode.WEIGHT,
        RamOpcode.WEIGHT,
        RamOpcode.ACTIVATION_START,
    ]
    assert [event.write_value for event in program.events] == [
        True,
        False,
        False,
        True,
        False,
        False,
    ]
    assert program.events[0].barrel_signal == WEIGHT_BARREL_OFFSET + 42
    assert program.events[2].barrel_signal == ACTIVATION_BARREL_OFFSET + 42
    assert program.barrel_count == 2


def test_long_hold_splits_without_rewriting_value() -> None:
    program = compile_segments([RamSegment(18, 7)])
    assert [event.duration_rt for event in program.events] == [8, 8, 2]
    assert [event.write_value for event in program.events] == [True, False, False]


def test_odd_duration_is_rejected() -> None:
    with pytest.raises(ValueError, match="multiples of 2 RT"):
        RamSegment(3, 7)


def test_activation_operand_range_can_null_the_signed_accumulator() -> None:
    assert RamSegment(2, 1357).value == 1357
    assert compile_segments([RamSegment(2, 1357)]).events[0].barrel_signal == 1387
    clear = RamSegment(8, 1372, RamOpcode.ACTIVATION_END)
    assert compile_segments([clear]).events[0].barrel_signal == 1387
    with pytest.raises(ValueError, match="outside"):
        RamSegment(2, 1372)
    with pytest.raises(ValueError, match="outside"):
        RamSegment(2, 1373)
    with pytest.raises(ValueError, match="outside"):
        RamSegment(2, -1)


def test_stacked_compression_requires_the_complete_column_to_match() -> None:
    program = compile_stacked_segments(
        [
            [RamSegment(2, 1), RamSegment(2, 1), RamSegment(2, 1)],
            [RamSegment(2, 2), RamSegment(2, 3), RamSegment(2, 3)],
        ]
    )
    assert [event.duration_rt for event in program.events] == [2, 4]
    assert [event.values for event in program.events] == [(1, 2), (1, 3)]


def test_stacked_schematic_shares_control_and_stacks_value_slices() -> None:
    program = compile_stacked_segments(
        [
            [RamSegment(2, 1), RamSegment(2, 1)],
            [RamSegment(2, 2), RamSegment(2, 3)],
        ]
    )
    schematic = build_stacked_ram_schematic(program)

    # First chronological column is closest to the output, at center x=3.
    assert "minecraft:barrel" in schematic.getBlockStateAt((4, 9, 0))
    assert "minecraft:barrel" in schematic.getBlockStateAt((4, 11, 0))
    # The next column remains complete because one stacked value changed.
    assert "minecraft:barrel" in schematic.getBlockStateAt((6, 9, 0))
    assert "minecraft:barrel" in schematic.getBlockStateAt((6, 11, 0))


def test_layer_stream_has_weight_start_threshold_and_end_events() -> None:
    weights = torch.tensor(
        [
            [1, 0],
            [0, 1],
            [-1, 0],
            [0, -1],
        ]
    )
    program = compile_segments(layer_segments(weights, [1, 2, 4]))
    assert [event.opcode for event in program.events] == [
        RamOpcode.WEIGHT,
        RamOpcode.WEIGHT,
        RamOpcode.ACTIVATION_START,
        RamOpcode.IDLE,
        RamOpcode.IDLE,
        RamOpcode.IDLE,
        RamOpcode.ACTIVATION_END,
    ]
    assert [event.value for event in program.events] == [
        0x28,
        0x14,
        512,
        1,
        1,
        2,
        1372,
    ]
    assert program.events[-1].value == 1372
    assert program.events[-1].barrel_signal == 1387
    assert program.events[-1].duration_rt == 8
    assert program.duration_rt == 7 * 8


def test_ram_stream_accepts_independent_biases_and_thresholds() -> None:
    weights = torch.zeros((4, 1), dtype=torch.int16)
    thresholds = torch.tensor(
        [
            [1, 3],
            [1, 3],
            [1, 4],
            [1, 4],
        ]
    )
    program = compile_segments(
        layer_segments(weights, thresholds, biases=[0, 1, 2, 3])
    )
    assert [event.duration_rt for event in program.events] == [8, 2, 2, 2, 2, 8, 4, 4, 8]
    assert [event.value for event in program.events] == [
        0,
        512,
        513,
        514,
        515,
        1,
        2,
        3,
        1372,
    ]
    assert program.events[1].opcode is RamOpcode.ACTIVATION_START
    assert program.events[-1].opcode is RamOpcode.ACTIVATION_END


def test_schematic_encodes_opcodes_delays_and_barrel_offset() -> None:
    program = compile_segments(
        [
            RamSegment(8, 23, RamOpcode.WEIGHT),
            RamSegment(4, 0, RamOpcode.ACTIVATION_START),
            RamSegment(2, None, RamOpcode.ACTIVATION_END),
        ]
    )
    schematic = build_ram_schematic(program)

    # Chronological values run outward from the output: centers 3, 5, 7.
    assert schematic.getBlockStateAt((4, 2, 3)).startswith("minecraft:observer")
    assert schematic.getBlockStateAt((4, 2, 2)) == "minecraft:air"
    assert schematic.getBlockStateAt((6, 2, 2)).startswith("minecraft:observer")
    assert schematic.getBlockStateAt((6, 2, 3)) == "minecraft:air"
    assert schematic.getBlockStateAt((8, 2, 2)).startswith("minecraft:observer")
    assert schematic.getBlockStateAt((8, 2, 3)).startswith("minecraft:observer")
    for center_x in (3, 5, 7):
        assert "repeater[delay=1,facing=east" in schematic.getBlockStateAt(
            (center_x, 1, 2)
        )
        assert (
            schematic.getBlockStateAt((center_x + 1, 1, 2))
            == "minecraft:blue_concrete"
        )
        assert schematic.getBlockStateAt((center_x + 1, 5, 1)).startswith(
            "minecraft:observer[facing=down"
        )
        assert schematic.getBlockStateAt((center_x + 1, 3, 2)).startswith(
            "minecraft:observer[facing=up"
        )
        assert schematic.getBlockStateAt((center_x + 1, 3, 3)).startswith(
            "minecraft:waxed_copper_bulb"
        )
        assert schematic.getBlockStateAt((center_x + 1, 4, 2)).startswith(
            "minecraft:observer[facing=up"
        )
        assert schematic.getBlockStateAt((center_x + 1, 4, 3)).startswith(
            "minecraft:observer[facing=up"
        )
        assert schematic.getBlockStateAt((center_x + 1, 5, 2)).startswith(
            "minecraft:observer[facing=west"
        )
        assert schematic.getBlockStateAt((center_x + 1, 5, 3)).startswith(
            "minecraft:observer[facing=north"
        )

    assert "delay=4" in schematic.getBlockStateAt((3, 4, 1))
    assert "delay=3" in schematic.getBlockStateAt((2, 4, 1))
    assert "delay=2" in schematic.getBlockStateAt((5, 4, 1))
    assert "delay=3" in schematic.getBlockStateAt((4, 4, 1))
    assert schematic.getBlockStateAt((7, 4, 1)) == "minecraft:blue_concrete"
    assert "delay=1" in schematic.getBlockStateAt((6, 4, 1))
    assert "delay=1" in schematic.getBlockStateAt((8, 4, 1))

    # The value cell removes 15, leaving packed byte + 15.
    assert "minecraft:barrel" in schematic.getBlockStateAt((4, 9, 0))
    assert program.events[0].barrel_signal == 53
    assert "mode=compare" in schematic.getBlockStateAt((3, 9, 3))


def test_network_compiles_to_one_ram_per_four_neuron_slice() -> None:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=8,
            layers=(
                MinecraftLayerConfig(
                    output_size=8,
                    weight_cycles=9,
                    activation_steps=3,
                ),
            ),
        )
    ).project_()
    programs = compile_network_ram(network)
    assert len(programs) == 2
    assert {program.duration_rt for program in programs} == {104}
    assert all(len(program.events) == 13 for program in programs)

    stacked = compile_network_stacked_ram(network)
    assert stacked.lane_count == 2
    assert stacked.duration_rt == 104
    assert len(stacked.events) == 13


def test_network_weights_follow_the_per_neuron_shifter_schedule() -> None:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=8,
            layers=(MinecraftLayerConfig(output_size=8, weight_cycles=9),),
        )
    )
    with torch.no_grad():
        network.layers[0].weight.zero_()
        first_lane = [(0, 7), (2, 0), (4, 2), (6, 4)]
        for temporal_slot, (output_index, input_index) in enumerate(first_lane):
            network.layers[0].weight[output_index, input_index] = (
                1 if temporal_slot % 2 == 0 else -1
            )

    first_lane = compile_network_ram(network.project_())[0]
    weight_events = [
        event for event in first_lane.events if event.opcode is RamOpcode.WEIGHT
    ]
    assert len(weight_events) == 9
    assert weight_events[0].role == "weight_cycle_0"
    assert weight_events[0].value == pack_weight_byte([1, -1, 1, -1])
    assert weight_events[-1].role == "weight_cycle_8"


def test_rom_export_transposes_logical_biases_into_physical_slices() -> None:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=8,
            layers=(
                MinecraftLayerConfig(
                    output_size=8,
                    weight_cycles=9,
                    activation_steps=2,
                ),
            ),
        )
    )
    with torch.no_grad():
        network.layers[0].weight.zero_()
        network.layers[0].bias.copy_(torch.arange(8, dtype=torch.float32))
        network.layers[0].threshold[:, 0] = torch.arange(
            1, 9, dtype=torch.float32
        )

    program = compile_network_stacked_ram(network.project_())
    bias_events = [
        event
        for event in program.events
        if event.role.startswith("activation_threshold_0_")
    ]
    assert [event.values for event in bias_events] == [
        (512, 513),
        (514, 515),
        (516, 517),
        (518, 519),
    ]
    threshold_events = [
        event
        for event in program.events
        if event.role.startswith("activation_threshold_1_")
    ]
    assert [event.values for event in threshold_events] == [
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 8),
    ]


def test_truncated_layer_ram_duration_matches_the_reported_schedule() -> None:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=24,
            layers=(
                MinecraftLayerConfig(
                    output_size=24,
                    weight_cycles=16,
                    activation_steps=3,
                ),
            ),
        )
    ).project_()
    program = compile_network_stacked_ram(network)
    timing = network.timing(include_output_handoff=True)
    assert sum(
        event.opcode is RamOpcode.WEIGHT for event in program.events
    ) == 16
    assert program.duration_rt == timing["first_result_redstone_ticks"]
