from mcnn_binary.v2 import build_folded_layer
from scripts.build_ordered_stack import build


def test_eight_by_eight_layer_has_one_solid_weight_wall():
    layer = build_folded_layer([[1] * 8 for _ in range(8)], [0] * 8)
    schematic = layer.schematic
    positions = schematic.getStructure().getBlockStates()
    wall = {(x, y, 3) for x in range(8) for y in range(8)}
    weight_shelves = {
        pos for pos in positions
        if pos[2] == 3 and schematic.getBlockDataAt(pos).startswith(
            "minecraft:chiseled_bookshelf"
        )
    }
    assert weight_shelves == wall
    assert len(layer.inputs) == len(layer.outputs) == 8
    assert all(y == -2 for _, y, _ in layer.inputs)
    assert [y for _, y, _ in layer.outputs] == list(range(8))

    for x, y, _ in wall:
        outbound = x % 2 == y % 2
        z = 1 if outbound else 5
        reader = schematic.getBlockDataAt((x, y, z))
        assert reader.startswith("minecraft:comparator")
        assert ("facing=south" if outbound else "facing=north") in reader

    for y in range(8):
        turn_x = 9 - y % 2
        center = schematic.getBlockDataAt((turn_x, y, 3))
        assert center.startswith(
            "minecraft:yellow_concrete" if y % 2 else "minecraft:comparator"
        )
        for z in (2, 4):
            block = schematic.getBlockDataAt((turn_x, y, z))
            assert block.startswith(
                "minecraft:comparator" if y % 2 else "minecraft:yellow_concrete"
            )


def test_ordered_stack_return_torches_feed_the_same_tower():
    schematic, manifest = build()
    return_lanes = manifest["handoff"]["lanes"][1::2]
    for lane in return_lanes:
        x, y, z = lane["tower_probe"]
        assert x == lane["next_input"] - 1
        assert schematic.getBlockDataAt((x, y, z)) == (
            "minecraft:redstone_wall_torch[facing=west,lit=true]"
        )
        assert schematic.getBlockDataAt((x + 1, y, z)) == "minecraft:green_concrete"
        assert schematic.getBlockDataAt((x + 1, y + 1, z)).startswith(
            "minecraft:redstone_wall_torch[facing=east,"
        )

    for lane in manifest["handoff"]["lanes"]:
        x, y, z = lane["terminal_bulb"]
        assert schematic.getBlockDataAt((x, y + 1, z)) == "minecraft:green_concrete"
        assert lane["tower_arrival_rt"] == 10 + lane["target_input_phase_rt"]

    # No torch hangs off the right edge of the return bank.
    x, y, z = return_lanes[-1]["tower_probe"]
    assert schematic.getBlockDataAt((x + 2, y, z)) == "minecraft:air"


def test_folded_hex_readout_maps_all_unary_counts_to_signal_strength():
    layer = build_folded_layer(
        [[0] * 4 for _ in range(16)],
        list(range(16)),
        threshold_gaps=[[1] * 14 for _ in range(16)],
    )
    for y, (output, taps) in enumerate(zip(layer.outputs, layer.threshold_taps, strict=True)):
        assert len(taps) == 15
        assert {x for x, _, _ in taps} == {-4}
        assert taps[0][2] == 5 - y % 2
        assert output == (-6, y, taps[-1][2] - 2)
        assert [taps[0][2] - z for _, _, z in taps] == list(range(0, 30, 2))
        assert layer.schematic.getBlockDataAt(output).endswith(f"{{OutputSignal:{y}}}")


def test_screen_shortcuts_keep_neighboring_circuits_isolated():
    from mcnn_binary.v2.input_screen import AIR, BLUE, BULB, NORTH_OBSERVER, _compact_horizontal

    path = tuple((0, 0, z) for z in range(4))
    relays = dict.fromkeys(path, NORTH_OBSERVER)
    assert _compact_horizontal(relays, path, lambda _: AIR) == 2
    assert [relays[pos] for pos in path] == [NORTH_OBSERVER, BLUE, BULB, NORTH_OBSERVER]

    for location, state in (
        ((1, 0, 1), BULB),
        ((0, -1, 2), "minecraft:redstone_wire[power=0]"),
        ((1, 0, 2), "minecraft:observer[facing=east,powered=false]"),
    ):
        relays = dict.fromkeys(path, NORTH_OBSERVER)
        assert _compact_horizontal(relays, path, lambda pos: state if pos == location else AIR) == 0
        assert all(block == NORTH_OBSERVER for block in relays.values())
