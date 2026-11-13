"""Source-layout preservation, binary arithmetic, and full saved NBT validation."""

import json

import mcschematic
import nbtlib
import pytest

from mcnn_hardware.h2b import (
    _idle,
    build_converter,
    conversion_trace,
    limits,
    load_reference,
    reference_constants,
    save_converter,
    validation_values,
)


def test_original_constants_explain_four_high_bit_stages():
    assert reference_constants() == [
        {"bit": 4, "gate": 31, "threshold": 31},
        {"bit": 5, "gate": 47, "threshold": 62},
        {"bit": 6, "gate": 79, "threshold": 109},
        {"bit": 7, "gate": 143, "threshold": 188},
    ]


def test_expansion_keeps_original_comparators_torches_and_insulation():
    original = load_reference()
    full = build_converter(8)
    for position in original.getStructure().getBlockStates():
        x, y, z = position
        state = original.getBlockStateAt(position)
        if x >= 16 or "barrel" in state:
            continue
        # Old bits4..7 map onto the high four modules of the new eight-bit unit.
        assert full.getBlockStateAt((x - 16, y - 1, z - 1)) == _idle(state)


def test_binary_decoding_exhaustive_for_small_widths_and_sparse_full_range():
    for bits in range(1, 9):
        for value in range(1 << bits):
            trace = conversion_trace(value, bits)
            assert trace["bits_lsb_first"] == [(value >> b) & 1 for b in range(bits)]
            assert trace["final_residual"] == 0
    values = validation_values(30)
    assert len(values) > 2000
    for value in values:
        trace = conversion_trace(value)
        assert trace["reconstructed"] == value
        assert trace["bits_lsb_first"] == [(value >> bit) & 1 for bit in range(30)]
        for stage in trace["stages_msb_first"]:
            assert 0 <= stage["residual"] <= stage["input"] <= (1 << 31) - 1


@pytest.mark.parametrize("bits", [0, 31, 32, True])
def test_width_rejects_overflow(bits):
    with pytest.raises(ValueError):
        limits(bits)


@pytest.mark.parametrize("value", [-1, 1 << 30, True])
def test_input_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        conversion_trace(value)


def test_saved_full_converter_constants_and_interfaces(tmp_path):
    path, manifest_path, vectors = save_converter(tmp_path / "h2b.schem")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["fixed_maximum"] == (1 << 30) - 1 + 450
    assert manifest["input_bookshelf"] == [0, 0, 0]
    saved = mcschematic.MCSchematic(str(path))
    assert saved.getStructure().getBounds() == ((-120, -1, -2), (2, 1, 2))
    expected = {(0, 0, 0): 0, (1, 0, 2): (1 << 30) - 1 + 450}
    for bit in range(30):
        expected[(4 * bit - 120, 0, -1)] = (1 << bit) + 15
        expected[(4 * bit + 1 - 120, 0, 1)] = (1 << bit) + 15 * (bit + 1)
        assert "redstone_wall_torch" in saved.getBlockStateAt((4 * bit + 1 - 120, 0, 0))
    actual = {}
    signs = 0
    for position in saved.getStructure().getBlockStates():
        state = saved.getBlockStateAt(position)
        assert "minecraft:barrel" not in state
        if "chiseled_bookshelf" in state:
            data = nbtlib.parse_nbt(
                "{" + saved.getBlockDataAt(position).split("{", 1)[1]
            )
            signal = int(data["last_interacted_slot"]) + 1
            assert str(data["components"]["minecraft:custom_name"]["text"]) == str(
                signal
            )
            actual[position] = signal
        elif "oak_wall_sign" in state:
            signs += 1
    assert actual == expected
    assert len(actual) == 62 and signs == 32
    assert saved.getBlockStateAt((2, 0, 1)) == "minecraft:air"
    assert len(vectors.read_text().splitlines()) == manifest["validation_count"] + 1
