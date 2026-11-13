"""Verify the sampling budget and every item in the saved chest library."""

import csv
import json

import mcschematic
import nbtlib
import pytest

from mcnn_hardware.bookshelf import (
    MAX_BOOKSHELF_SIGNAL,
    bookshelf_block,
    bookshelf_item,
)
from mcnn_hardware.bookshelf_library import library_values, main


def test_values_cover_dense_range_and_all_power_of_two_boundaries():
    values = library_values()
    selected = set(values)
    assert len(values) == len(selected) == 2011
    assert len(values) <= 2024
    assert values == tuple(sorted(selected))
    assert set(range(1025)) <= selected
    assert values[0] == 0 and values[-1] == (1 << 31) - 1
    required = {
        (1 << k) + c
        for k in range(32)
        for c in range(-16, 17)
        if 0 <= (1 << k) + c <= MAX_BOOKSHELF_SIGNAL
    }
    assert required <= selected
    # The extra probes use fixed fractional spacing, with increasing absolute gaps.
    for exponent in range(10, 31):
        base = 1 << exponent
        assert {base + base * j // 15 for j in range(1, 15)} <= selected


@pytest.mark.parametrize("signal", [0, 1, 1024, (1 << 30) + 16, (1 << 31) - 1])
def test_block_and_item_use_same_signed_int_encoding(signal):
    block = nbtlib.parse_nbt("{" + bookshelf_block(signal).split("{", 1)[1])
    item = nbtlib.parse_nbt(bookshelf_item(signal, 0))
    data = item["components"]["minecraft:block_entity_data"]
    assert str(data["id"]) == "minecraft:chiseled_bookshelf"
    assert (
        block["components"]["minecraft:custom_name"]
        == item["components"]["minecraft:custom_name"]
    )
    assert str(block["components"]["minecraft:custom_name"]["text"]) == str(signal)
    assert "CustomName" not in block
    assert isinstance(data["last_interacted_slot"], nbtlib.Int)
    assert (
        int(data["last_interacted_slot"])
        == int(block["last_interacted_slot"])
        == signal - 1
    )


@pytest.mark.parametrize("signal", [-1, 1 << 31, 0.5, True])
def test_unrepresentable_signals_rejected(signal):
    with pytest.raises(ValueError):
        bookshelf_item(signal, 0)
    with pytest.raises(ValueError):
        bookshelf_block(signal)


@pytest.mark.parametrize("slot", [-1, 27, True])
def test_invalid_chest_slots_rejected(slot):
    with pytest.raises(ValueError):
        bookshelf_item(1, slot)


def test_exported_library_items_signs_and_csv_match(tmp_path, monkeypatch):
    path = tmp_path / "bookshelves.schem"
    monkeypatch.setattr("sys.argv", ["mcnn-bookshelf-library", "--output", str(path)])
    main()
    loaded = mcschematic.MCSchematic(str(path))
    assert loaded.getStructure().getBounds() == ((0, 0, -1), (1, 37, 0))
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest["item_count"] == 2011
    assert manifest["double_chest_count"] == 38
    assert manifest["values"] == list(library_values())
    by_coordinate = {}
    values = []
    chest_count = sign_count = 0
    for position in loaded.getStructure().getBlockStates():
        state = loaded.getBlockStateAt(position)
        if "minecraft:chest[" in state:
            chest_count += 1
            data = nbtlib.parse_nbt(
                "{" + loaded.getBlockDataAt(position).split("{", 1)[1]
            )
            for item in data["Items"]:
                assert str(item["id"]) == "minecraft:chiseled_bookshelf"
                assert int(item["count"]) == 1
                parts = item["components"]
                signal = int(str(parts["minecraft:custom_name"]["text"]))
                encoded = int(
                    parts["minecraft:block_entity_data"]["last_interacted_slot"]
                )
                assert signal == encoded + 1
                assert (
                    str(parts["minecraft:block_entity_data"]["id"])
                    == "minecraft:chiseled_bookshelf"
                )
                key = (*position, int(item["Slot"]))
                assert key not in by_coordinate
                by_coordinate[key] = (signal, encoded)
                values.append(signal)
        elif "minecraft:oak_wall_sign[" in state:
            sign_count += 1
            data = nbtlib.parse_nbt(
                "{" + loaded.getBlockDataAt(position).split("{", 1)[1]
            )
            lines = [str(line) for line in data["front_text"]["messages"]]
            assert lines[0] == "Strengths"
            assert lines[1].isdigit() and lines[2].isdigit()
    assert (chest_count, sign_count) == (76, 38)
    assert sorted(values) == list(library_values())
    with path.with_suffix(".csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 2011
    for row in records:
        key = tuple(
            int(row[field]) for field in ("chest_x", "chest_y", "chest_z", "slot")
        )
        assert by_coordinate[key] == (
            int(row["signal"]),
            int(row["last_interacted_slot"]),
        )
