"""Paste-ready schematic export for vertically stacked event ROMs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import mcschematic

from .ram import StackedRamProgram, build_stacked_ram_schematic

CONTROL_OUTPUT_REPEATER = (3, 4, 1)
PRECEDING_CONTROL_REPEATER = (2, 4, 1)
OMITTED_CONTROL_FIXTURE = {
    (0, 4, 1),
    (0, 5, 1),
    (1, 3, 1),
    (1, 4, 1),
    (2, 3, 1),
    (2, 4, 1),
    (2, 5, 1),
}
SignText = Sequence[str]


def _annotation_sign(lines: Sequence[str], *, facing: str = "south") -> str:
    if len(lines) != 4:
        raise ValueError("a sign annotation requires exactly four lines")
    if facing not in {"north", "south", "east", "west"}:
        raise ValueError("wall-sign facing must be horizontal")
    messages = ",".join(f"'{line}'" for line in lines)
    return (
        f"minecraft:oak_wall_sign[facing={facing},waterlogged=false]{{"
        "front_text:{color:\"black\",has_glowing_text:0b,"
        f"messages:[{messages}]}}"
        ",back_text:{color:\"black\",has_glowing_text:0b,"
        "messages:['','','','']},is_waxed:0b}"
    )


def _sign_annotations(
    program: StackedRamProgram, sign_texts: Sequence[SignText]
) -> tuple[tuple[tuple[int, int, int], SignText], ...]:
    if len(sign_texts) > len(program.events):
        raise ValueError("cannot attach more signs than the ROM has event modules")
    return tuple(
        ((1 + 2 * index, 0, 1), lines)
        for index, lines in enumerate(sign_texts)
    )


def _output_comparator(program: StackedRamProgram) -> tuple[int, int, int]:
    return (3, 9 + 2 * (program.lane_count - 1), 3)


def _relative(
    coordinate: tuple[int, int, int], origin: tuple[int, int, int]
) -> list[int]:
    return [value - offset for value, offset in zip(coordinate, origin, strict=True)]


def _add_swap_clearance(schematic: mcschematic.MCSchematic) -> None:
    minimum, maximum = schematic.getStructure().getBounds()
    end_x = maximum[0] + 1
    top_y = maximum[1] + 1
    for y in range(minimum[1], top_y + 1):
        for z in range(minimum[2], maximum[2] + 1):
            schematic.setBlock((end_x, y, z), "minecraft:air")
    for x in range(minimum[0], end_x + 1):
        for z in range(minimum[2], maximum[2] + 1):
            schematic.setBlock((x, top_y, z), "minecraft:air")


def build_paste_ready_schematic(
    program: StackedRamProgram,
    *,
    sign_texts: Sequence[SignText] = (),
) -> mcschematic.MCSchematic:
    """Build an anchored ROM with optional signs on its top value lane."""
    complete = build_stacked_ram_schematic(program)
    schematic = mcschematic.MCSchematic()
    omitted = OMITTED_CONTROL_FIXTURE | {
        (2, 9 + 2 * lane, 3) for lane in range(program.lane_count)
    }
    for position in complete.getStructure().getBlockStates():
        if position not in omitted:
            schematic.setBlock(position, complete.getBlockDataAt(position))
    anchor = _output_comparator(program)
    schematic.getStructure().translate(tuple(-value for value in anchor))
    _add_swap_clearance(schematic)
    for position, lines in _sign_annotations(program, sign_texts):
        schematic.setBlock(position, _annotation_sign(lines))
    return schematic


def _paste_manifest(
    bounds_min: tuple[int, int, int], program: StackedRamProgram
) -> dict[str, object]:
    anchor = _output_comparator(program)
    return {
        "description": (
            "stand on the topmost output comparator and //paste with air so "
            "the explicit clearance removes a previous ROM"
        ),
        "player_coordinate": [0, 0, 0],
        "terminal_comparator_coordinate": [0, 0, 0],
        "worldedit_offset": list(bounds_min),
        "included_interface": {
            "output_repeater": _relative(CONTROL_OUTPUT_REPEATER, anchor),
            "first_sustain_repeater": _relative((4, 4, 1), anchor),
            "first_sustain_delay_rt": 3,
        },
        "required_existing_interface": {
            "coordinate": _relative(PRECEDING_CONTROL_REPEATER, anchor),
            "block": "minecraft:repeater[delay=3,facing=west,locked=false,powered=false]",
        },
        "clearance": {"top_air_layers": 1, "end_air_columns": 1},
    }


def save_rom(
    output_dir: Path,
    stem: str,
    program: StackedRamProgram,
    manifest: dict[str, object],
    *,
    sign_texts: Sequence[SignText] = (),
    manifest_path: Path | None = None,
) -> tuple[Path, Path]:
    """Save one anchored schematic and its complete JSON manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations = _sign_annotations(program, sign_texts)
    schematic = build_paste_ready_schematic(program, sign_texts=sign_texts)
    schematic_path = output_dir / f"{stem}.schem"
    schematic.save(
        str(output_dir), schematic_path.stem, mcschematic.Version.JE_1_21_5
    )
    bounds_min, _ = schematic.getStructure().getBounds()
    manifest["paste_origin"] = _paste_manifest(bounds_min, program)
    if annotations:
        manifest["signs"] = [
            {"coordinate": list(position), "lines": list(lines)}
            for position, lines in annotations
        ]
    saved_manifest = manifest_path or output_dir / f"{stem}.json"
    saved_manifest.parent.mkdir(parents=True, exist_ok=True)
    saved_manifest.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="ascii"
    )
    return schematic_path, saved_manifest
