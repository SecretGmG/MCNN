import json

import pytest
import torch
from mcnn_binary.v2.folded import MAX, _plan
from mcnn_binary.v2.stack import load_stack_layout, plan_stack, validate_geometry

from mcnn_neural.folded import export_folded
from mcnn_neural.folded_training import FoldedNetwork


def test_train_and_export_share_deep_mixed_width_layout(tmp_path):
    layout = plan_stack((8, 16, 8, 12, 8), full_weight_range=True)
    validate_geometry(layout)
    model = FoldedNetwork(layout)
    assert layout.layers[0].weight_bounds()[0][:2] == ((15 - MAX, 15), (-15, MAX - 15))
    assert layout.layers[1].inputs != tuple(range(16))

    with torch.no_grad():
        model.layers[0].weight[0, :].fill_(-2 * MAX)
        model.layers[0].bias.fill_(2 * MAX)
    x = torch.randint(2, (16, 8))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model(x).sum().backward()
    optimizer.step()
    model.eval()
    graph = model.to_network("mixed", {})
    for i, layer in enumerate(model.layers):
        weights, biases, _ = layer.integers()
        for y, (row, bias) in enumerate(
            zip(weights.long().tolist(), biases.long().tolist(), strict=True)
        ):
            _plan(row, bias, y)
            if layer.idle_low:
                assert bias <= 0
        if i == 0:
            assert weights[0, 0] < -15
    assert model(x).tolist() == [graph.evaluate(row) for row in x.tolist()]
    schematic, manifest = export_folded(graph, tmp_path / "mixed", layout=layout)
    assert schematic.is_file() and manifest.is_file()


def test_default_weight_cap_and_full_range_checkpoint(tmp_path):
    layout = plan_stack((4, 4))
    assert layout.layers[0].weight_bounds() == (((-15, 15),) * 4,) * 4
    model = FoldedNetwork(layout)
    with torch.no_grad():
        model.layers[0].weight[0].copy_(torch.tensor([-32.0, 30.0, 32.0, -30.0]))
    assert model.layers[0].integers()[0][0].tolist() == [-15, 15, 15, -15]
    export_folded(model.to_network("capped", {}), tmp_path / "capped.schem")

    full = plan_stack((4, 4), full_weight_range=True)
    uncapped = FoldedNetwork(full)
    with torch.no_grad():
        uncapped.layers[0].weight[0, 0] = -32
    checkpoint = uncapped.to_network("full", {})
    with pytest.raises(ValueError, match="exceeds ±15"):
        export_folded(checkpoint, tmp_path / "rejected.schem")
    saved = full.to_dict()
    del saved["full_weight_range"]
    legacy = tmp_path / "layout.json"
    legacy.write_text(json.dumps(saved))
    export_folded(checkpoint, tmp_path / "full.schem", layout=load_stack_layout(legacy))
    model.initialize_from(checkpoint, clip_weights=True)
    assert model.layers[0].integers()[0][0, 0] == -15


def test_guarded_export_connects_first_layer_only(tmp_path):
    from mcnn_binary.v2 import input_launch_phases
    from mcschematic import MCSchematic

    layout = plan_stack((12, 8, 12, 8))
    model = FoldedNetwork(layout)
    checkpoint = model.to_network("guarded", {})
    bare_path, bare_manifest = export_folded(
        checkpoint, tmp_path / "bare", layout=layout
    )
    guarded_path, guarded_manifest = export_folded(
        checkpoint, tmp_path / "guarded", layout=layout, input_guard=True
    )
    bare, guarded = MCSchematic(str(bare_path)), MCSchematic(str(guarded_path))
    plain = json.loads(bare_manifest.read_text())
    manifest = json.loads(guarded_manifest.read_text())
    origin = plain["paste_origin"]
    assert origin == manifest["paste_origin"]

    def at(schematic, pos):
        relative = tuple(
            value - anchor for value, anchor in zip(pos, origin, strict=True)
        )
        return schematic.getBlockDataAt(relative)

    ports = manifest["input_guard"]["ports"]
    assert [p["clock_tap_gt"] for p in ports] == [
        4 + 2 * t for t in input_launch_phases(12)
    ]
    for pos in plain["inputs"]:
        assert not at(guarded, pos).startswith("minecraft:lever")
    for pos in bare.getStructure().getBlockStates():
        _, y, z = (value + anchor for value, anchor in zip(pos, origin, strict=True))
        if y >= 0 or z >= 7 or y < -2:
            assert guarded.getBlockDataAt(pos) == bare.getBlockDataAt(pos)
    for port in ports:
        x, y, z = port["data"]
        assert at(guarded, (x, y, z)) == "minecraft:air"
        assert at(guarded, (x, y, z + 1)) == "minecraft:white_concrete"
        x, y, z = port["output"]
        assert at(guarded, (x ^ 1, y - 2, z)) == "minecraft:redstone_torch[lit=true]"
        assert at(guarded, (x, y - 1, z)) == at(bare, (x, y - 1, z))
        assert at(guarded, (x, y, z)) == at(bare, (x, y, z))


def test_screen_maps_placed_pixels_to_first_layer_weights(tmp_path):
    import mcschematic
    import nbtlib

    from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal

    weights = tuple(range(-8, 8))
    graph = Network(Signal(16), metadata={"image": [4, 4]})
    graph.add(BinaryAffine("scores", (weights,) * 4, (0,) * 4))
    graph.add(MonotonicActivation("step", ((0,),) * 4))
    schematic, manifest = export_folded(
        graph, tmp_path / "screen", with_input_screen=True
    )
    hardware = mcschematic.MCSchematic(str(schematic))
    spec = json.loads(manifest.read_text())
    assert spec["paste_origin"] == [-1, -2, 0]
    assert hardware.getBlockDataAt((0, 2, 0)).startswith("minecraft:chiseled_bookshelf")
    assert hardware.getBlockDataAt((0, 0, 0)) == "minecraft:air"

    def at(pos):
        relative = tuple(
            value - anchor
            for value, anchor in zip(pos, spec["paste_origin"], strict=True)
        )
        return hardware.getBlockDataAt(relative)

    clock = spec["input_guard"]
    pixels = spec["input_screen"]["pixels"]
    assert spec["inputs"] == [pixel["position"] for pixel in pixels]
    assert at(tuple(clock["run_switch"])).endswith("powered=false]")
    for logical, pixel in enumerate(pixels):
        row, column = divmod(logical, 4)
        lane = ((3 - row) * 4 + 3 - column) ^ 1
        assert pixel["guard_lane"] == lane
        assert spec["physical_to_logical_inputs"][0][lane] == logical
        x, y, z = pixel["position"]
        assert at((x, y, z)) == "minecraft:air"
        assert at((x + 1, y, z)).startswith("minecraft:observer[facing=west")
        px, py, pz = clock["ports"][lane]["data"]
        # The shortest rows turn down after one or two observers.
        if px == x + 2:
            assert at((x + 2, y, z)).startswith("minecraft:observer[facing=west")
        elif px > x + 2:
            assert at((x + 2, y, z)) == "minecraft:blue_concrete"
            assert at((x + 3, y, z)).startswith("minecraft:waxed_copper_bulb")
        assert py == -10
        assert at((px, py, pz)).startswith("minecraft:comparator[facing=north")
        assert pixel["terminal_bulb"] == [px, py, pz - 1]
        for neuron in range(4):
            # The torch towers swap adjacent shelf columns on alternating rows.
            shelf = at((lane ^ (neuron % 2), neuron, 3))
            tag = nbtlib.parse_nbt("{" + shelf.split("{", 1)[1])
            assert (
                int(tag["last_interacted_slot"]) + 1
                == 15 - (-1) ** (neuron + lane) * -weights[logical]
            )


def test_hex_weights_paste_matches_full_export_at_reference_shelf(tmp_path):
    import mcschematic
    import nbtlib

    from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal

    def model(weight, bias, gap):
        graph = Network(Signal(16), metadata={"image": [4, 4]})
        graph.add(BinaryAffine("hidden", ((weight,) * 16,) * 8, (bias,) * 8))
        graph.add(MonotonicActivation("hidden_step", ((0,),) * 8))
        graph.add(BinaryAffine("scores", ((weight,) * 8,) * 4, (bias,) * 4))
        graph.add(MonotonicActivation("hex", (tuple(i * gap for i in range(15)),) * 4))
        return graph

    old_file, _ = export_folded(
        model(1, -2, 2), tmp_path / "old", with_input_screen=True
    )
    candidate = model(-3, -7, 4)
    full_file, full_manifest = export_folded(
        candidate, tmp_path / "full", with_input_screen=True
    )
    patch_file, patch_manifest = export_folded(
        candidate, tmp_path / "weights", with_input_screen=True, weights_only=True
    )
    full = json.loads(full_manifest.read_text())
    patch = json.loads(patch_manifest.read_text())
    assert full["paste_origin"] == patch["paste_origin"] == [-1, -2, 0]
    assert patch["circuit_bounds"] == full["bounds"]
    assert full["physical_to_logical_inputs"] == patch["physical_to_logical_inputs"]
    for path, manifest in ((full_file, full), (patch_file, patch)):
        document = nbtlib.load(path)
        assert list(document["Offset"]) == manifest["paste_offset"]
        assert (
            list(document["Metadata"]["WorldEdit"]["Offset"])
            == manifest["paste_offset"]
        )
        assert [document["Metadata"][f"WEOffset{axis}"] for axis in "XYZ"] == manifest[
            "paste_offset"
        ]

    before, after, update = (
        mcschematic.MCSchematic(str(p)) for p in (old_file, full_file, patch_file)
    )
    assert after.getBlockDataAt((0, 2, 0)).startswith("minecraft:chiseled_bookshelf")
    assert after.getBlockDataAt((0, 0, 0)) == "minecraft:air"
    patch_positions = set(update.getStructure().getBlockStates())
    assert len(patch_positions) == 16 * 8 + 8 * 4 + 2 * (8 + 4) + 14 * 4
    for pos in patch_positions:
        state = update.getBlockDataAt(pos)
        assert state.startswith("minecraft:chiseled_bookshelf")
        assert state == after.getBlockDataAt(pos)
    for pos in after.getStructure().getBlockStates():
        if (
            after.getBlockDataAt(pos).startswith("minecraft:chiseled_bookshelf")
            and pos not in patch_positions
        ):
            assert before.getBlockDataAt(pos) == after.getBlockDataAt(pos)


def test_screen_polarity_preserves_scores_and_all_bulbs_start_off(tmp_path):
    import itertools

    from mcschematic import MCSchematic

    from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal
    from mcnn_neural.folded import complement_inputs, idle_low_network

    graph = Network(Signal(4), metadata={"image": [2, 2]})
    graph.add(BinaryAffine("hidden", ((2, -3, 4, 1), (-2, 1, -4, 3), (1,) * 4, (-1,) * 4),
                           (-2, 1, 0, 2)))
    graph.add(MonotonicActivation("bits", ((0,), (1,), (0,), (-1,))))
    graph.add(BinaryAffine("scores", ((1, 2, -3, 4),) * 4, (1, 0, -1, -2)))
    graph.add(MonotonicActivation("hex", (tuple(range(-3, 12)),) * 4))
    physical = idle_low_network(complement_inputs(graph))
    for pixels in itertools.product((0, 1), repeat=4):
        assert physical.evaluate([1 - x for x in pixels]) == graph.evaluate(pixels)
    # Stopping the guard forces physical zero, independent of screen content.
    first, activation = physical.modules[:2]
    assert all(b <= t[0] for b, t in zip(first.bias, activation.thresholds, strict=True))
    path, manifest = export_folded(graph, tmp_path / "all_off", with_input_screen=True)
    hardware = MCSchematic(str(path))
    bulbs = [hardware.getBlockDataAt(p) for p in hardware.getStructure().getBlockStates()
             if "copper_bulb" in hardware.getBlockDataAt(p)]
    assert bulbs and all("lit=false" in state for state in bulbs)
    # A bulb can be unlit while held powered by the stopped clock bus.
    assert any("powered=true" in state for state in bulbs)
    assert json.loads(manifest.read_text())["physical_input_encoding"] == "1 - pixel"
