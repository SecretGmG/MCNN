"""Threshold gaps, strict boundaries, bookshelf NBT and ungated geometry."""

import itertools
import json

import mcschematic
import nbtlib
import pytest
from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL

from mcnn_binary.activation_export import (
    build_threshold_schematic,
    compile_threshold_plan,
    export_threshold_schematic,
    trace_threshold_plan,
)


def test_exhaustive_threshold_chain_handles_signed_sums_equalities_and_duplicate_thresholds():
    weights = [[2, -1], [-2, 1], [0, 0], [0, 0]]
    bias = [0, 0, -2, 0]
    thresholds = [[-2, 0, 1], [-1, -1, 2], [-3, -2, 10], [0, 0, 0]]
    plan = compile_threshold_plan(weights, bias, thresholds)
    assert plan.rows[0].subtractions == (0, 2, 1)
    assert plan.rows[1].subtractions == (0, 0, 3)
    for inputs in itertools.product((0, 1), repeat=2):
        result = trace_threshold_plan(plan, list(inputs))
        for i, row in enumerate(result["neurons"]):
            raw = sum(w * x for w, x in zip(weights[i], inputs)) + bias[i]
            assert row["output"] == sum(raw > t for t in thresholds[i])
            assert row["activation"] == sorted(row["activation"], reverse=True)
            assert 0 <= row["output"] <= 3


def test_bookshelf_endpoints_and_capacity_checks():
    m = MAX_BOOKSHELF_SIGNAL
    plan = compile_threshold_plan([[0], [0]], [m, 0], [[m - 1, m, m], [-m, 0, 0]])
    assert trace_threshold_plan(plan, [0])["outputs"] == [1, 1]
    with pytest.raises(ValueError, match="capacity"):
        compile_threshold_plan([[0]], [m], [[-1, 0, 0]])
    with pytest.raises(ValueError, match="capacity"):
        compile_threshold_plan([[0]], [0], [[0, m + 1]])
    for invalid in ([[2, 1]], [[0.5]], [[]]):
        with pytest.raises(ValueError):
            compile_threshold_plan([[0]], [0], invalid)


def test_tail_only_has_no_gates_and_constants_are_one_block_closer(tmp_path):
    plan = compile_threshold_plan([[1, -1], [1, -1]], [1, 1], [[0, 2, 5], [0, 2, 5]])
    full = build_threshold_schematic(plan)
    tail = build_threshold_schematic(plan, activation_only=True)
    for output in range(2):
        for j, signal in enumerate((0, 2, 3)):
            origin = (output + 2 * j, output, 0)
            x, y, z = origin
            assert (
                tail.getBlockStateAt((x, y + 1, 0))
                == "minecraft:comparator[facing=west,mode=subtract,powered=false]"
            )
            assert (
                tail.getBlockStateAt((x, y + 1, 1))
                == "minecraft:comparator[facing=south,mode=subtract,powered=false]"
            )
            pos = (x, y + 1, 2)
            assert (
                tail.getBlockStateAt(pos)
                == "minecraft:chiseled_bookshelf[facing=north]"
            )
            nbt = nbtlib.parse_nbt("{" + tail.getBlockDataAt(pos).split("{", 1)[1])
            assert int(nbt["last_interacted_slot"]) == signal - 1
            assert str(nbt["components"]["minecraft:custom_name"]["text"]) == str(
                signal
            )
            assert tail.getBlockStateAt((x, y + 1, 3)) == "minecraft:air"
    assert not any(
        "torch" in block or "repeater" in block or "redstone_wire" in block
        for block in (
            tail.getBlockStateAt(pos) for pos in tail.getStructure().getBlockStates()
        )
    )
    paths = export_threshold_schematic(plan, tmp_path / "test.schem")
    manifest = json.loads(paths[2].read_text())
    assert manifest["activation_anchor"] == [4, 0, 0]
    assert manifest["neurons"][0]["stages"][0]["constant"] == [4, 1, 2]
    for path, expected in zip(paths[:2], (full, tail), strict=True):
        actual = mcschematic.MCSchematic(str(path))
        assert actual.getStructure().getBounds() == expected.getStructure().getBounds()
        for pos in expected.getStructure().getBlockStates():
            assert actual.getBlockStateAt(pos) == expected.getBlockStateAt(pos)
