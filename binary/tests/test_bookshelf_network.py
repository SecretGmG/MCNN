"""Physical i32 bounds, precision, independent subtraction traces and saved NBT."""

import itertools
import json

import mcschematic
import nbtlib
import pytest
import torch
from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL as M

from mcnn_binary import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig
from mcnn_binary.bookshelf_debug import build_bookshelf_debug_network
from mcnn_binary.export_plan import compile_export_plan, trace_export_plan
from mcnn_binary.network import weight_bounds
from mcnn_binary.portable import (
    infer,
    load_portable_model,
    portable_model,
    save_portable_model,
)
from mcnn_binary.schematic import build_schematic, export_network, save_schematic
from scripts.build_bookshelf_debug import build


def test_asymmetric_bounds_and_precision_are_preserved():
    network = build_bookshelf_debug_network()
    assert weight_bounds(network.config, 0) == (-15, M - 15)
    assert weight_bounds(network.config, 1) == (15 - M, 15)
    assert network.layers[0].weight.dtype == torch.float64
    assert network.layers[0].discrete_weight()[0, 0].item() == M - 15
    assert network.layers[0].discrete_weight()[4, 0].item() == 2**24 + 1
    with torch.no_grad():
        network.layers[0].weight[0, 0] = 1e20
        network.layers[0].weight[1, 0] = -1e20
    network.project_()
    assert network.layers[0].weight[0, 0].item() == M - 15
    assert network.layers[0].weight[1, 0].item() == 15 - M
    with pytest.raises(ValueError, match="float64"):
        network.float().layers[0].discrete_weight()


def test_exhaustive_debug_matches_integer_model_and_physical_steps():
    network = build_bookshelf_debug_network()
    plan = compile_export_plan(network, constant_source="bookshelf")
    portable = portable_model(network)
    for x, y, distractor in itertools.product((0, 1), repeat=3):
        inputs = [x, y, distractor]
        expected = [4 * (x and not y) + 8 * (not x and y), 7, 1, 0]
        batch = torch.tensor([inputs], dtype=torch.float64)
        assert network(batch, mode="exact").tolist() == [expected]
        assert network(batch, mode="ste").tolist() == [expected]
        assert infer(portable, inputs) == expected
        stages = trace_export_plan(plan, inputs)
        assert stages[-1]["outputs"] == expected
        gates = [int(x and not y)] * 2 + [int(not x and y)] * 2
        assert stages[0]["outputs"] == gates * 2 + [1, 1]
        for stage in stages:
            for neuron in stage["neurons"]:
                residuals = neuron["residuals"]
                assert all(0 <= value <= M for value in residuals)
                assert residuals == sorted(residuals, reverse=True)


def test_large_integer_roundtrip_and_training_gradients(tmp_path):
    network = build_bookshelf_debug_network()
    loaded = BinaryNetwork.load(network.save(tmp_path / "model.pt"))
    portable = load_portable_model(
        save_portable_model(network, tmp_path / "model.json")
    )
    assert loaded.layers[0].weight.dtype == torch.float64
    assert portable["layers"][0]["weights"][4][0] == 2**24 + 1
    inputs = torch.tensor(
        list(itertools.product((0.0, 1.0), repeat=3)), dtype=torch.float64
    )
    assert torch.equal(network(inputs, mode="exact"), loaded(inputs, mode="exact"))
    network(inputs, mode="ste").sum().backward()
    assert all(torch.isfinite(param.grad).all() for param in network.parameters())


def test_exported_constants_retain_zero_and_full_i32_values(tmp_path):
    network = build_bookshelf_debug_network()
    plan = compile_export_plan(network, constant_source="bookshelf")
    path, manifest_path = export_network(
        network, tmp_path / "large.schem", constant_source="bookshelf"
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["constant_source"] == "bookshelf"
    assert manifest["constant_max_signal"] == M
    assert "barrel_stack_limit" not in manifest
    saved = mcschematic.MCSchematic(str(path))
    expected = {}
    for layer in plan.layers:
        for output, neuron in enumerate(layer.neurons):
            expected[layer.bias_position(output)] = neuron.bias_signal
            for source, signal in enumerate(neuron.weight_signals):
                if signal is not None:
                    x, y, z = layer.module_origin(output, source)
                    expected[(x, y + 1, z + 3)] = signal
    assert {0, M} <= set(expected.values())
    for position in saved.getStructure().getBlockStates():
        assert saved.getBlockStateAt(position) != "minecraft:barrel"
    for position, signal in expected.items():
        assert "minecraft:chiseled_bookshelf" in saved.getBlockStateAt(position)
        data = nbtlib.parse_nbt("{" + saved.getBlockDataAt(position).split("{", 1)[1])
        assert int(data["last_interacted_slot"]) == signal - 1
        assert str(data["components"]["minecraft:custom_name"]["text"]) == str(signal)
        assert "CustomName" not in data
    assert save_schematic(
        network, tmp_path / "plain.schem", constant_source="bookshelf"
    ).exists()


def test_source_bounds_compensated_overflow_and_invalid_sources(tmp_path):
    network = build_bookshelf_debug_network()
    for source in ("barrel", "unknown"):
        with pytest.raises(ValueError):
            export_network(
                network, tmp_path / "invalid" / "model.schem", constant_source=source
            )
        assert not (tmp_path / "invalid").exists()
    with pytest.raises(ValueError):
        build_schematic(
            compile_export_plan(network, constant_source="bookshelf"),
            constant_source="barrel",
        )
    overflow = BinaryNetwork(
        BinaryNetworkConfig(
            2,
            (BinaryLayerConfig(1),),
            input_max=1,
            weight_mode="bookshelf",
            bias_min=-M,
        )
    )
    with torch.no_grad():
        overflow.layers[0].weight.fill_(M - 15)
        overflow.layers[0].bias.zero_()
    with pytest.raises(ValueError, match="capacity"):
        compile_export_plan(overflow, constant_source="bookshelf")
    # A configured software model can exceed a physical row's one-sided bound.
    wrong_polarity = BinaryNetwork(
        BinaryNetworkConfig(
            1,
            (BinaryLayerConfig(2),),
            input_max=1,
            weight_min=-20,
            weight_max=20,
            bias_min=-M,
        )
    )
    with torch.no_grad():
        wrong_polarity.layers[0].weight.copy_(torch.tensor([[-16.0], [16.0]]))
        wrong_polarity.layers[0].bias.fill_(50)
    with pytest.raises(ValueError, match="weights must be"):
        compile_export_plan(wrong_polarity, constant_source="bookshelf")


def test_debug_generator_writes_complete_acceptance_artifacts(tmp_path):
    build(tmp_path)
    assert len((tmp_path / "truth-table.csv").read_text().splitlines()) == 9
    traces = json.loads((tmp_path / "traces.json").read_text())
    assert len(traces) == 8
    assert all(row["outputs"][1:] == [7, 1, 0] for row in traces)
    assert (tmp_path / "network.schem").is_file()


def test_cli_can_export_an_existing_bounded_model_with_bookshelves(
    tmp_path, monkeypatch
):
    from mcnn_binary.debug import build_debug_network
    from scripts.export_schematic import main

    model = build_debug_network().save(tmp_path / "small.pt")
    output = tmp_path / "small.schem"
    monkeypatch.setattr(
        "sys.argv",
        [
            "export_schematic",
            str(model),
            "--constant-source",
            "bookshelf",
            "--output",
            str(output),
        ],
    )
    main()
    manifest = json.loads(output.with_suffix(".manifest.json").read_text())
    assert manifest["constant_source"] == "bookshelf"
    assert manifest["constant_max_signal"] == M
    loaded = mcschematic.MCSchematic(str(output))
    assert "chiseled_bookshelf" in loaded.getBlockStateAt((-1, 1, 0))
