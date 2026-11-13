"""Check actual block/item inventories over the complete hardware range."""

import mcschematic
import nbtlib
import pytest

from mcnn_hardware import (
    BARREL_SLOTS,
    MAX_SIGNAL_STRENGTH,
    STACK_LIMIT,
    barrel_block,
    barrel_item,
    item_count_for_signal,
    item_stacks,
)
from mcnn_hardware.library import build_barrel_library, main


def strength(counts):
    total = sum(counts)
    return 0 if total == 0 else 1 + 14 * total // BARREL_SLOTS


def test_full_range_in_placed_blocks_and_inventory_items():
    assert (STACK_LIMIT, MAX_SIGNAL_STRENGTH) == (99, 1387)
    for signal in range(MAX_SIGNAL_STRENGTH + 1):
        counts = item_stacks(signal)
        assert len(counts) <= BARREL_SLOTS
        assert all(1 <= count <= 99 for count in counts)
        assert sum(counts) == item_count_for_signal(signal)
        assert strength(counts) == signal
        if signal:
            assert (
                0 if sum(counts) == 1 else 1 + 14 * (sum(counts) - 1) // BARREL_SLOTS
            ) < signal
        block = nbtlib.parse_nbt("{" + barrel_block(signal).split("{", 1)[1])
        items = block["Items"]
        assert tuple(int(item["count"]) for item in items) == counts
        assert all(str(item["id"]) == "minecraft:bow" for item in items)
        item = nbtlib.parse_nbt(barrel_item(signal, 26))
        assert int(item["Slot"]) == 26
        components = item["components"]
        assert str(components["minecraft:custom_name"]["text"]) == str(signal)
        assert (
            tuple(
                int(entry["item"]["count"])
                for entry in components["minecraft:container"]
            )
            == counts
        )
        assert block["CustomName"] == components["minecraft:custom_name"]


@pytest.mark.parametrize("signal", [-1, 1388, 0.5, True, float("nan")])
def test_reject_invalid_signals(signal):
    for function in (item_count_for_signal, item_stacks, barrel_block):
        with pytest.raises(ValueError):
            function(signal)
    with pytest.raises(ValueError):
        barrel_item(signal, 0)


@pytest.mark.parametrize("slot", [-1, 27, 0.5, True])
def test_reject_invalid_inventory_slots(slot):
    with pytest.raises(ValueError):
        barrel_item(0, slot)


def test_library_contains_each_signal_once_and_survives_save(tmp_path, monkeypatch):
    output = tmp_path / "barrels.schem"
    monkeypatch.setattr("sys.argv", ["mcnn-barrel-library", "--output", str(output)])
    main()
    saved = mcschematic.MCSchematic(str(output))
    expected = build_barrel_library()
    assert saved.getStructure().getBounds() == expected.getStructure().getBounds()
    signals = []
    for entity in nbtlib.load(output)["BlockEntities"]:
        if str(entity["Id"]) != "minecraft:chest":
            continue
        for barrel in entity["Items"]:
            parts = barrel["components"]
            signal = int(str(parts["minecraft:custom_name"]["text"]))
            counts = [
                int(entry["item"]["count"]) for entry in parts["minecraft:container"]
            ]
            assert strength(counts) == signal
            signals.append(signal)
    assert sorted(signals) == list(range(1388))
