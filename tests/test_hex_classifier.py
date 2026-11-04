from __future__ import annotations

import json

import pytest
import torch
from nbtlib import load

from mcnn.hex_classifier import (
    DISPLAY_SIZE,
    HEX_LABELS,
    PIXEL_ON,
    build_hex_classifier,
    classify_physical,
    expected_physical_scores,
    glyph_bits,
    hex_classifier_manifest,
    hex_classifier_program,
    logical_to_physical,
    physical_to_logical,
    verify_hex_classifier,
)
from mcnn.rom_schematic import build_paste_ready_schematic, save_rom
from scripts.build_hex_classifier import (
    ROM_SIGN_TEXTS,
    build_glyph_reference_schematic,
)


def test_physical_logical_screen_permutation_round_trips() -> None:
    physical = torch.arange(DISPLAY_SIZE, dtype=torch.float32).reshape(1, -1)
    logical = physical_to_logical(physical)
    assert logical.tolist() == [
        [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    ]
    assert torch.equal(logical_to_physical(logical), physical)


def test_canonical_glyphs_produce_exact_physical_scores() -> None:
    network = build_hex_classifier()
    inputs = glyph_bits() * PIXEL_ON
    scores = classify_physical(network, inputs)
    assert torch.equal(scores, expected_physical_scores(inputs))
    assert scores.diagonal().tolist() == [15] * DISPLAY_SIZE
    assert scores.argmax(dim=1).tolist() == list(range(DISPLAY_SIZE))


def test_every_binary_screen_matches_the_score_definition() -> None:
    verification = verify_hex_classifier(build_hex_classifier())
    assert verification["binary_inputs_checked"] == 65_536
    assert verification["class_scores_checked"] == 65_536 * DISPLAY_SIZE
    assert verification["maximum_absolute_error"] == 0
    assert verification["all_scores_exact"]
    assert verification["canonical_predictions"] == list(HEX_LABELS)
    assert verification["canonical_accuracy"] == 1.0


def test_classifier_rom_has_expected_physicality_and_duration() -> None:
    network = build_hex_classifier()
    layer = network.layers[0]
    program = hex_classifier_program()
    timing = network.timing(include_output_handoff=True)
    assert network.config.input_max == 1
    assert int(layer.bias.min().item()) == -8
    assert int(layer.bias.max().item()) == -3
    assert torch.equal(
        layer.threshold,
        torch.arange(1, 15, dtype=torch.float32).expand(DISPLAY_SIZE, -1),
    )
    assert program.lane_count == 4
    assert program.duration_rt == 264
    assert timing["first_result_redstone_ticks"] == 264
    assert timing["first_result_seconds"] == pytest.approx(26.4)
    assert network.physicality()["maximum_post_bias_signal"] == 15
    assert network.physicality()["within_accumulator_limit"]


def test_classifier_rom_annotations_are_attached_and_saved(tmp_path) -> None:
    network = build_hex_classifier()
    program = hex_classifier_program()
    verification = verify_hex_classifier(network)
    schematic = build_paste_ready_schematic(program, sign_texts=ROM_SIGN_TEXTS)
    for index, _ in enumerate(ROM_SIGN_TEXTS):
        position = (1 + 2 * index, 0, 1)
        assert schematic.getBlockStateAt(position).startswith(
            "minecraft:oak_wall_sign[facing=south"
        )
        support = (position[0], position[1], position[2] - 1)
        assert schematic.getBlockStateAt(support) != "minecraft:air"

    schematic_path, manifest_path = save_rom(
        tmp_path,
        "hex4_classifier_rom",
        program,
        hex_classifier_manifest(network, program, verification),
        sign_texts=ROM_SIGN_TEXTS,
    )
    saved = load(schematic_path)
    manifest = json.loads(manifest_path.read_text(encoding="ascii"))
    assert int(saved["Width"]) > 0
    assert len(saved["BlockEntities"]) >= 2
    assert manifest["signs"][1]["lines"] == [
        "Runtime",
        "264 RT",
        "26.4 seconds",
        "incl. handoff",
    ]


def test_glyph_reference_uses_black_pixels_and_white_separators() -> None:
    schematic = build_glyph_reference_schematic()
    assert schematic.getStructure().getBounds() == ((0, 0, 0), (18, 0, 18))
    assert schematic.getBlockStateAt((0, 0, 0)) == "minecraft:black_concrete"
    assert schematic.getBlockStateAt((4, 0, 0)) == "minecraft:white_concrete"
    assert schematic.getBlockStateAt((0, 0, 4)) == "minecraft:white_concrete"
    assert schematic.getBlockStateAt((18, 0, 18)) == "minecraft:white_concrete"
