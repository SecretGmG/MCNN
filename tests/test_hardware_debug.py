from __future__ import annotations

import math

from nbtlib import load

from mcnn.hardware_debug import (
    FOUR_LAYER_ACTIVATION_STEPS,
    FOUR_LAYER_PHYSICAL_TARGETS,
    FOUR_LAYER_WEIGHT_CYCLES,
    FINAL_HANDOFF_ASSIGNMENTS,
    PRIMARY_TARGETS,
    THREE_SLICE_DEBUG_ASSIGNMENTS,
    THREE_SLICE_SECOND_LAYER_ASSIGNMENTS,
    TWO_SLICE_EXTREMES_TARGETS,
    build_single_slice_binary_activation_debug,
    build_single_slice_multilayer_binary_debug,
    build_three_slice_single_layer_debug,
    build_three_slice_four_layer_debug,
    build_three_slice_final_handoff_debug,
    build_three_slice_padded_handoff_debug,
    build_three_slice_sparse_debug,
    build_three_slice_two_layer_debug,
    build_two_slice_extremes_debug,
    build_validation_network,
    single_slice_binary_activation_manifest,
    single_slice_binary_activation_program,
    single_slice_multilayer_binary_manifest,
    single_slice_multilayer_binary_program,
    three_slice_single_layer_manifest,
    three_slice_four_layer_manifest,
    three_slice_four_layer_program,
    three_slice_final_handoff_manifest,
    three_slice_final_handoff_program,
    three_slice_padded_handoff_manifest,
    three_slice_padded_handoff_program,
    three_slice_single_layer_program,
    three_slice_sparse_manifest,
    three_slice_sparse_program,
    three_slice_two_layer_manifest,
    three_slice_two_layer_program,
    two_slice_extremes_manifest,
    two_slice_extremes_program,
    validation_manifest,
    validation_program,
)
from mcnn.high_signal import (
    MAX_SIGNAL_STRENGTH,
    glitched_item_stacks,
    item_count_for_signal,
)
from scripts.build_debug_roms import (
    build_barrel_library,
    build_paste_ready_schematic,
    save_single_slice_binary_activation_debug,
    save_single_slice_multilayer_binary_debug,
    save_three_slice_single_layer_debug,
    save_three_slice_four_layer_debug,
    save_three_slice_final_handoff_debug,
    save_three_slice_padded_handoff_debug,
    save_three_slice_sparse_debug,
    save_three_slice_two_layer_debug,
    save_two_slice_extremes_debug,
    save_validation_rom,
)


def test_every_high_signal_strength_is_exactly_representable() -> None:
    for signal in range(MAX_SIGNAL_STRENGTH + 1):
        count = item_count_for_signal(signal)
        actual = 0 if count == 0 else math.floor(1 + 14 * count / 27)
        assert actual == signal
        stacks = glitched_item_stacks(signal)
        assert sum(stack for _, stack in stacks) == count
        assert all(1 <= stack <= 99 for _, stack in stacks)


def test_barrel_library_contains_the_complete_range() -> None:
    schematic = build_barrel_library()
    minimum, maximum = schematic.getStructure().getBounds()
    assert minimum == (0, 0, -1)
    assert maximum[0] == 1
    assert "minecraft:chest" in schematic.getBlockStateAt((0, 0, 0))
    assert "minecraft:chest" in schematic.getBlockStateAt((1, maximum[1], 0))


def test_validation_network_matches_the_primary_trace() -> None:
    manifest = validation_manifest()
    ascending = next(
        vector
        for vector in manifest["test_vectors"]
        if vector["name"] == "ascending"
    )
    assert [stage["outputs"] for stage in ascending["stages"]] == [
        list(values) for values in PRIMARY_TARGETS
    ]
    assert [layer["weight_cycles"] for layer in manifest["layers"]] == [8, 6, 7]
    assert [layer["input_phase_cycles"] for layer in manifest["layers"]] == [
        3,
        1,
        1,
    ]
    assert [layer["output_range"] for layer in manifest["layers"]] == [
        [0, 2],
        [0, 2],
        [0, 3],
    ]
    assert manifest["layers"][0]["decision_boundaries_by_logical_neuron"] == 4 * [
        [0, 1],
        [0, 2],
        [0, 3],
    ]
    assert manifest["layers"][2]["decision_boundaries_by_logical_neuron"] == 4 * [
        [0, 1, 3],
        [0, 2, 5],
        [0, 3, 7],
    ]


def test_validation_program_matches_network_timing() -> None:
    network = build_validation_network()
    program = validation_program()
    assert program.lane_count == 3
    assert program.duration_rt == 248
    assert program.duration_rt == network.timing(
        include_output_handoff=True
    )["first_result_redstone_ticks"]


def test_three_slice_single_layer_debug_covers_the_circulating_stream() -> None:
    manifest = three_slice_single_layer_manifest()
    assert manifest["assignments"] == [
        {"output": output, "cycle": cycle, "source": source}
        for output, cycle, source in THREE_SLICE_DEBUG_ASSIGNMENTS
    ]
    assert sorted(item["source"] for item in manifest["assignments"]) == list(
        range(12)
    )
    assert [
        [(cycle, byte) for cycle, byte in enumerate(lane) if byte != "0x00"]
        for lane in manifest["lane_weight_bytes_hex"]
    ] == [
        [(4, "0x01"), (5, "0x04"), (11, "0x02"), (12, "0x08")],
        [(0, "0x02"), (1, "0x08"), (6, "0x01"), (7, "0x04")],
        [(2, "0x02"), (3, "0x08"), (8, "0x01"), (9, "0x04")],
    ]
    vectors = {vector["name"]: vector for vector in manifest["test_vectors"]}
    ascending = list(range(1, 13))
    expected = [ascending[source] for _, _, source in THREE_SLICE_DEBUG_ASSIGNMENTS]
    assert vectors["ascending"]["expected_outputs"] == expected
    assert vectors["all_max"]["expected_outputs"] == [15] * 12
    assert three_slice_single_layer_program().duration_rt == 232
    assert build_three_slice_single_layer_debug().layers[0].shifter_phase_cycles == 3


def test_three_slice_two_layer_debug_validates_the_phase_one_handoff() -> None:
    manifest = three_slice_two_layer_manifest()
    assert [layer["input_phase_cycles"] for layer in manifest["layers"]] == [3, 1]
    assert manifest["layers"][1]["assignments"] == [
        {"output": output, "cycle": cycle, "source": source}
        for output, cycle, source in THREE_SLICE_SECOND_LAYER_ASSIGNMENTS
    ]
    physical = manifest["physical_ascending_test"]
    assert physical["stages"][0]["outputs"] == [
        12,
        11,
        10,
        9,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
    ]
    assert physical["expected_outputs"] == [
        5,
        7,
        1,
        3,
        2,
        4,
        9,
        11,
        10,
        12,
        6,
        8,
    ]
    assert three_slice_two_layer_program().duration_rt == 464
    assert build_three_slice_two_layer_debug().layers[1].shifter_phase_cycles == 1


def test_three_slice_sparse_debug_uses_short_layers_and_distinct_activations() -> None:
    manifest = three_slice_sparse_manifest()
    assert [layer["weight_cycles"] for layer in manifest["layers"]] == [4, 5]
    assert [layer["output_range"] for layer in manifest["layers"]] == [
        [0, 3],
        [0, 5],
    ]
    assert [len(layer["assignments"]) for layer in manifest["layers"]] == [12, 24]
    assert manifest["physical_test"]["stages"][0]["outputs"] == [
        0,
        0,
        3,
        3,
        0,
        3,
        3,
        3,
        0,
        3,
        3,
        3,
    ]
    assert manifest["physical_test"]["expected_outputs"] == [
        5,
        3,
        3,
        5,
        5,
        0,
        3,
        5,
        5,
        3,
        3,
        5,
    ]
    assert three_slice_sparse_program().duration_rt == 152
    assert [layer.activation_steps for layer in build_three_slice_sparse_debug().layers] == [3, 5]


def test_three_slice_four_layer_debug_compresses_to_lowest_slice() -> None:
    manifest = three_slice_four_layer_manifest()
    assert [layer["weight_cycles"] for layer in manifest["layers"]] == list(
        FOUR_LAYER_WEIGHT_CYCLES
    )
    assert [layer["output_range"][1] for layer in manifest["layers"]] == list(
        FOUR_LAYER_ACTIVATION_STEPS
    )
    assert [len(layer["assignments"]) for layer in manifest["layers"]] == [
        24,
        24,
        24,
        8,
    ]
    assert manifest["lowest_output_slice"] == {
        "physical_indices": [8, 9, 10, 11],
        "logical_indices": [2, 5, 8, 11],
    }
    assert [stage["outputs"] for stage in manifest["physical_test"]["stages"]] == [
        list(values) for values in FOUR_LAYER_PHYSICAL_TARGETS
    ]
    assert manifest["physical_test"]["expected_outputs"] == [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        2,
        3,
        4,
    ]
    assert three_slice_four_layer_program().duration_rt == 264
    assert build_three_slice_four_layer_debug().physicality()[
        "within_accumulator_limit"
    ]


def test_final_handoff_debug_marks_each_cycle_in_one_physical_neuron() -> None:
    manifest = three_slice_final_handoff_manifest()
    final = manifest["final_layer"]
    assert final["assignments"] == [
        {"output": output, "cycle": cycle, "source": source}
        for output, cycle, source in FINAL_HANDOFF_ASSIGNMENTS
    ]
    assert final["lane_weight_bytes_hex"] == [
        ["0x00", "0x00", "0x00", "0x00"],
        ["0x00", "0x00", "0x00", "0x00"],
        ["0x08", "0x04", "0x02", "0x01"],
    ]
    expected_progression = (
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 2, 0],
        [1, 1, 2, 2],
    )
    assert [
        item["signed_values"][-4:]
        for item in final["accumulator_progression"]
    ] == [list(values) for values in expected_progression]
    stages = manifest["physical_test"]["stages"]
    assert [stage["outputs"] for stage in stages[:3]] == [
        list(values) for values in FOUR_LAYER_PHYSICAL_TARGETS[:3]
    ]
    assert manifest["physical_test"]["expected_outputs"] == [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        2,
        2,
    ]
    assert three_slice_final_handoff_program().duration_rt == 248
    assert build_three_slice_final_handoff_debug().physicality()[
        "within_accumulator_limit"
    ]


def test_padded_handoff_changes_only_layer_three_activation_duration() -> None:
    baseline = three_slice_final_handoff_manifest()
    padded = three_slice_padded_handoff_manifest()
    assert padded["controlled_change"] == {
        "layer": 2,
        "activation_steps": 3,
        "decision_boundaries": [0, 1, 512],
        "extra_subtraction": 511,
        "added_duration_rt": 8,
    }
    assert padded["final_layer"] == baseline["final_layer"]
    assert padded["physical_test"]["stages"] == baseline["physical_test"][
        "stages"
    ]
    assert three_slice_padded_handoff_program().duration_rt == 256
    assert (
        three_slice_padded_handoff_program().duration_rt
        - three_slice_final_handoff_program().duration_rt
        == 8
    )
    network = build_three_slice_padded_handoff_debug()
    assert [layer.activation_steps for layer in network.layers] == [3, 4, 3, 2]
    assert network.layers[2].ordered_post_bias_thresholds(
        rounded=True
    )[0].tolist() == [1, 512]


def test_single_slice_binary_debug_intentionally_uses_unsafe_duration() -> None:
    manifest = single_slice_binary_activation_manifest()
    assert manifest["lane_weight_bytes_hex"] == [
        "0x00",
        "0x00",
        "0x00",
        "0x00",
        "0x0F",
    ]
    assert manifest["activation"] == {
        "logical_output_range": [0, 1],
        "decision_boundaries": [[0], [0], [0], [0]],
        "start_to_end_rt": 8,
        "diagnosed_safe_minimum_rt": 24,
        "intentionally_unpadded": True,
    }
    vectors = {vector["name"]: vector for vector in manifest["test_vectors"]}
    assert vectors["alternating_low"]["expected_outputs"] == [0, 1, 0, 1]
    assert vectors["alternating_high"]["expected_outputs"] == [1, 0, 1, 0]
    assert vectors["all_zero"]["expected_outputs"] == [0, 0, 0, 0]
    assert vectors["all_max"]["expected_outputs"] == [1, 1, 1, 1]
    assert single_slice_binary_activation_program().duration_rt == 56
    assert [
        layer.activation_steps
        for layer in build_single_slice_binary_activation_debug().layers
    ] == [1]


def test_single_slice_multilayer_binary_debug_exercises_short_handoffs() -> None:
    manifest = single_slice_multilayer_binary_manifest()
    assert [layer["lane_weight_bytes_hex"] for layer in manifest["layers"]] == [
        ["0x00", "0x00", "0x00", "0x00", "0x0F"],
        ["0x00", "0x00", "0x10", "0x4A", "0x00"],
        ["0x00", "0x00", "0x00", "0x2C", "0x2D"],
    ]
    assert [layer["logical_biases"] for layer in manifest["layers"]] == [
        [0, 0, 0, 0],
        [0, -1, 0, -1],
        [0, 1, -1, 0],
    ]
    vectors = {vector["name"]: vector for vector in manifest["test_vectors"]}
    assert [stage["outputs"] for stage in vectors["alternating_low"]["stages"]] == [
        [0, 1, 0, 1],
        [1, 1, 1, 1],
        [1, 1, 0, 1],
    ]
    assert [stage["outputs"] for stage in vectors["alternating_high"]["stages"]] == [
        [1, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 1, 0],
    ]
    assert single_slice_multilayer_binary_program().duration_rt == 168
    assert [
        layer.activation_steps
        for layer in build_single_slice_multilayer_binary_debug().layers
    ] == [1, 1, 1]


def test_two_slice_extremes_debug_covers_ranges_widths_and_biases() -> None:
    manifest = two_slice_extremes_manifest()
    assert [layer["weight_cycles"] for layer in manifest["layers"]] == [9, 1, 5]
    assert [layer["output_range"] for layer in manifest["layers"]] == [
        [0, 15],
        [0, 1],
        [0, 2],
    ]
    assert manifest["layers"][0]["logical_biases"] == [
        120,
        119,
        118,
        117,
        -124,
        -125,
        -134,
        -135,
    ]
    assert any(
        assignment["cycle"] == 4
        for assignment in manifest["layers"][2]["assignments"]
    )
    primary = next(
        vector
        for vector in manifest["test_vectors"]
        if vector["name"] == "all_max_primary"
    )
    assert [stage["outputs"] for stage in primary["stages"]] == [
        list(values) for values in TWO_SLICE_EXTREMES_TARGETS
    ]
    assert [stage["outputs"] for stage in primary["physical_stages"]] == [
        [0, 2, 4, 14, 1, 3, 5, 15],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 2, 1, 1, 1, 0, 2, 2],
    ]
    assert two_slice_extremes_program().duration_rt == 288
    assert two_slice_extremes_program().lane_count == 2
    network = build_two_slice_extremes_debug()
    assert network.physicality()["maximum_post_bias_signal"] == 135
    assert network.physicality()["within_accumulator_limit"]


def test_paste_ready_rom_anchors_on_the_upper_comparator() -> None:
    schematic = build_paste_ready_schematic(validation_program())
    for y in (0, -2, -4):
        assert schematic.getBlockStateAt((0, y, 0)) == (
            "minecraft:comparator[facing=east,mode=compare,powered=false]"
        )
    minimum, maximum = schematic.getStructure().getBounds()
    assert maximum[1] == 1
    assert minimum[1] < -4


def test_validation_artifacts_are_valid_schematics(tmp_path) -> None:
    schematic_path, manifest_path = save_validation_rom(tmp_path)
    schematic = load(schematic_path)
    assert int(schematic["Width"]) > 0
    assert int(schematic["Height"]) > 0
    assert int(schematic["Length"]) > 0
    assert manifest_path.read_text(encoding="ascii").endswith("\n")

    probe_path, probe_manifest = save_three_slice_single_layer_debug(tmp_path)
    assert int(load(probe_path)["Width"]) > 0
    assert probe_manifest.read_text(encoding="ascii").endswith("\n")

    two_layer_path, two_layer_manifest = save_three_slice_two_layer_debug(tmp_path)
    assert int(load(two_layer_path)["Width"]) > 0
    assert two_layer_manifest.read_text(encoding="ascii").endswith("\n")

    sparse_path, sparse_manifest = save_three_slice_sparse_debug(tmp_path)
    assert int(load(sparse_path)["Width"]) > 0
    assert sparse_manifest.read_text(encoding="ascii").endswith("\n")

    four_layer_path, four_layer_manifest = save_three_slice_four_layer_debug(
        tmp_path
    )
    assert int(load(four_layer_path)["Width"]) > 0
    assert four_layer_manifest.read_text(encoding="ascii").endswith("\n")

    handoff_path, handoff_manifest = save_three_slice_final_handoff_debug(
        tmp_path
    )
    assert int(load(handoff_path)["Width"]) > 0
    assert handoff_manifest.read_text(encoding="ascii").endswith("\n")

    padded_path, padded_manifest = save_three_slice_padded_handoff_debug(
        tmp_path
    )
    assert int(load(padded_path)["Width"]) > 0
    assert padded_manifest.read_text(encoding="ascii").endswith("\n")
    binary_path, binary_manifest = save_single_slice_binary_activation_debug(
        tmp_path
    )
    assert int(load(binary_path)["Width"]) > 0
    assert binary_manifest.read_text(encoding="ascii").endswith("\n")

    multilayer_path, multilayer_manifest = (
        save_single_slice_multilayer_binary_debug(tmp_path)
    )
    assert int(load(multilayer_path)["Width"]) > 0
    assert multilayer_manifest.read_text(encoding="ascii").endswith("\n")

    extremes_path, extremes_manifest = save_two_slice_extremes_debug(tmp_path)
    assert int(load(extremes_path)["Width"]) > 0
    assert extremes_manifest.read_text(encoding="ascii").endswith("\n")
