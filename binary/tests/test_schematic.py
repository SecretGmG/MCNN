"""Calibration, physical eligibility, legacy layout parity and file roundtrips."""

import json
from pathlib import Path

import mcschematic
import nbtlib
import pytest
import torch

from mcnn_binary import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig
from mcnn_binary.debug import build_debug_network
from mcnn_binary.export_plan import compile_export_plan
from mcnn_binary.schematic import (
    CircuitBuilder,
    build_schematic,
    export_network,
    save_schematic,
)
from mcnn_binary.signals import (
    MAX_SIGNAL,
    STACK_LIMIT,
    barrel_block,
    item_count_for_signal,
    item_stacks,
)


def test_every_barrel_strength_has_exact_inventory():
    for signal in range(MAX_SIGNAL + 1):
        counts = item_stacks(signal)
        assert len(counts) <= 27
        assert all(1 <= count <= STACK_LIMIT for count in counts)
        total = sum(counts)
        assert total == item_count_for_signal(signal)
        assert (0 if total == 0 else 1 + 14 * total // 27) == signal
        # Parse real block entity NBT, not only the arithmetic helper.
        entity = nbtlib.parse_nbt("{" + barrel_block(signal).split("{", 1)[1])
        assert sum(int(item["count"]) for item in entity["Items"]) == total
    for invalid in (-1, MAX_SIGNAL + 1, 0.5, True):
        with pytest.raises(ValueError):
            item_count_for_signal(invalid)


def test_debug_plan_preserves_zero_signal_endpoint_weights():
    plan = compile_export_plan(build_debug_network())
    assert plan.layers[2].neurons[1].weight_signals == (0, 0, 0, None)
    assert plan.layers[2].neurons[2].weight_signals == (0, None, None, 30)
    assert plan.layers[2].neurons[1].bias_signal == 45
    schematic = build_schematic(plan)
    assert schematic.getBlockStateAt((15, 2, 3)) == "minecraft:barrel"
    assert schematic.getBlockStateAt((21, 2, 3)) == "minecraft:air"


def test_signal_plan_and_geometry_match_frozen_layout():
    fixture = json.loads((Path(__file__).parent / "fixtures/layout.json").read_text())
    network = build_debug_network()
    plan = compile_export_plan(network)
    for layer, (bias, weights) in zip(plan.layers, fixture["signals"], strict=True):
        assert [n.bias_signal for n in layer.neurons] == bias
        assert [
            [0 if v is None else v for v in n.weight_signals] for n in layer.neurons
        ] == weights
    schematic = build_schematic(plan)
    assert set(schematic.getStructure().getBlockStates()) == {
        tuple(b["position"]) for b in fixture["blocks"]
    }
    for block in fixture["blocks"]:
        pos = tuple(block["position"])
        assert schematic.getBlockStateAt(pos) == block["state"]
        if block["state"] == "minecraft:barrel":
            entity = nbtlib.parse_nbt(
                "{" + schematic.getBlockDataAt(pos).split("{", 1)[1]
            )
            assert (
                sum(int(i["count"]) for i in entity.get("Items", []))
                == block["item_count"]
            )
            assert all(str(i["id"]) == "minecraft:bow" for i in entity.get("Items", []))


def test_long_delay_connector_is_complete():
    builder = CircuitBuilder()
    builder.connector(7, 19)
    schematic = builder.schematic
    for z in (-6, -7, -8):
        assert "repeater" in schematic.getBlockStateAt((7, -3, z))
    assert "delay=1" in schematic.getBlockStateAt((7, -3, -8))
    assert schematic.getBlockStateAt((7, -2, -9)) == "minecraft:redstone_wire"
    assert schematic.getBlockStateAt((7, -1, -9)) == "minecraft:purple_concrete"


def one_layer(*, activation="bounded_integer", bounds=(0, 15), input_max=1):
    network = BinaryNetwork(
        BinaryNetworkConfig(
            input_size=1,
            input_max=input_max,
            bias_min=-1000,
            layers=(
                BinaryLayerConfig(
                    1, activation=activation, output_min=bounds[0], output_max=bounds[1]
                ),
            ),
        )
    )
    with torch.no_grad():
        network.layers[0].weight.fill_(1)
        network.layers[0].bias.zero_()
    return network


def test_binary_final_output_is_normalized():
    schematic = build_schematic(one_layer(activation="binary_step"))
    assert "repeater" in schematic.getBlockStateAt((1, 1, -1))
    assert "facing=north" in schematic.getBlockStateAt((1, 1, -1))
    assert "redstone_wire" in build_schematic(one_layer()).getBlockStateAt((1, 1, -1))


def test_rejects_unsupported_models_before_writing(tmp_path):
    models = [one_layer(input_max=15), one_layer(bounds=(0, 7))]
    hidden_analog = BinaryNetwork(
        BinaryNetworkConfig(
            1,
            (BinaryLayerConfig(1, activation="bounded_integer"), BinaryLayerConfig(1)),
            input_max=1,
        )
    )
    models.append(hidden_analog)
    for bias in (-17, MAX_SIGNAL + 1):
        model = one_layer()
        with torch.no_grad():
            model.layers[0].bias.fill_(bias)
        models.append(model)
    oversized_weights = one_layer()
    oversized_weights.config = BinaryNetworkConfig(
        1, (BinaryLayerConfig(1),), input_max=1, weight_max=MAX_SIGNAL
    )
    oversized_weights.layers[0].network_config = oversized_weights.config
    with torch.no_grad():
        oversized_weights.layers[0].weight.fill_(MAX_SIGNAL)
    models.append(oversized_weights)
    for network in models:
        with pytest.raises(ValueError):
            export_network(network, tmp_path / "invalid/model.schem")
        assert not (tmp_path / "invalid").exists()


def test_saved_schematic_roundtrip_and_manifest(tmp_path):
    network = build_debug_network()
    path, manifest_path = export_network(network, tmp_path / "network.schem")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["input_control_blocks"] == [[0, -3, 2], [2, -3, 2], [4, -3, 2]]
    assert manifest["outputs"] == [[21, 1, -1], [22, 2, -1], [23, 3, -1]]
    assert nbtlib.load(path)["DataVersion"] == 4325
    loaded = mcschematic.MCSchematic(str(path))
    expected = build_schematic(network)
    assert loaded.getStructure().getBounds() == expected.getStructure().getBounds()
    for position in expected.getStructure().getBlockStates():
        assert loaded.getBlockStateAt(position) == expected.getBlockStateAt(position)
        if loaded.getBlockStateAt(position) in (
            "minecraft:barrel",
            "minecraft:oak_wall_sign[facing=north,waterlogged=false]",
        ):
            nbtlib.parse_nbt("{" + loaded.getBlockDataAt(position).split("{", 1)[1])
    assert (
        save_schematic(network, tmp_path / "extensionless").name
        == "extensionless.schem"
    )


def test_both_row_polarities_encode_every_supported_weight():
    network = BinaryNetwork(
        BinaryNetworkConfig(
            31,
            (BinaryLayerConfig(2, activation="bounded_integer"),),
            input_max=1,
        )
    )
    with torch.no_grad():
        network.layers[0].weight.copy_(torch.arange(-15, 16).repeat(2, 1))
        network.layers[0].bias.fill_(1)
    layer = compile_export_plan(network).layers[0]
    for output, neuron in enumerate(layer.neurons):
        decoded = [
            0 if signal is None else (signal - 15 if output % 2 == 0 else 15 - signal)
            for signal in neuron.weight_signals
        ]
        assert decoded == list(range(-15, 16))
        offset = sum(
            signal if output % 2 == 0 else 15
            for signal in neuron.weight_signals
            if signal is not None
        )
        assert neuron.bias_signal - offset == 1


def test_saved_signs_use_plain_text_components(tmp_path):
    path = save_schematic(build_debug_network(), tmp_path / "signs.schem")
    signs = [
        entity
        for entity in nbtlib.load(path)["BlockEntities"]
        if str(entity["Id"]) == "minecraft:oak_wall_sign"
    ]
    assert len(signs) == 3
    assert sorted(str(entity["front_text"]["messages"][0]) for entity in signs) == [
        "0",
        "1",
        "2",
    ]
    for entity in signs:
        assert [str(line) for line in entity["front_text"]["messages"]][1:] == [
            "",
            "",
            "",
        ]
        assert [str(line) for line in entity["back_text"]["messages"]] == [
            "",
            "",
            "",
            "",
        ]


def test_binary_export_accepts_shared_capacity_above_old_limit(tmp_path):
    network = one_layer()
    with torch.no_grad():
        network.layers[0].bias.fill_(MAX_SIGNAL - 16)
    plan = compile_export_plan(network)
    assert MAX_SIGNAL == 1387
    assert plan.layers[0].neurons[0].bias_signal == 1387
    path, manifest = export_network(network, tmp_path / "maximum.schem")
    assert json.loads(manifest.read_text())["barrel_stack_limit"] == 99
    assert path.is_file()
