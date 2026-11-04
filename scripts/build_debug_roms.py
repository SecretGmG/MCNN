"""Build the canonical validation ROM and high-signal barrel library."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mcschematic

from mcnn.hardware_debug import (
    single_slice_binary_activation_manifest,
    single_slice_binary_activation_program,
    single_slice_multilayer_binary_manifest,
    single_slice_multilayer_binary_program,
    three_slice_final_handoff_manifest,
    three_slice_final_handoff_program,
    three_slice_four_layer_manifest,
    three_slice_four_layer_program,
    three_slice_padded_handoff_manifest,
    three_slice_padded_handoff_program,
    three_slice_single_layer_manifest,
    three_slice_single_layer_program,
    three_slice_sparse_manifest,
    three_slice_sparse_program,
    three_slice_two_layer_manifest,
    three_slice_two_layer_program,
    two_slice_extremes_manifest,
    two_slice_extremes_program,
    validation_manifest,
    validation_program,
)
from mcnn.high_signal import BARREL_SLOTS, MAX_SIGNAL_STRENGTH, barrel_item
from mcnn.ram import StackedRamProgram, build_stacked_ram_schematic


DOUBLE_CHEST_SLOTS = 2 * BARREL_SLOTS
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


def _chest_block(first: int, last: int, range_first: int, range_last: int, chest_type: str) -> str:
    name = f"Signals {range_first:04d}-{range_last:04d}"
    items = ",".join(
        barrel_item(signal, signal - first) for signal in range(first, last + 1)
    )
    return (
        f"minecraft:chest[facing=north,type={chest_type},waterlogged=false]{{"
        f'CustomName:{{text:"{name}",italic:0b}},Items:[{items}]'
        "}"
    )


def _range_sign(first: int, last: int) -> str:
    return (
        "minecraft:oak_wall_sign[facing=north,waterlogged=false]{"
        "front_text:{color:\"black\",has_glowing_text:0b,"
        f'messages:[\'Signals\',\'{first:04d}-{last:04d}\',\'\',\'\']}}'
        ",back_text:{color:\"black\",has_glowing_text:0b,"
        "messages:['','','','']},is_waxed:0b}"
    )


def build_barrel_library() -> mcschematic.MCSchematic:
    schematic = mcschematic.MCSchematic()
    chest_count = (MAX_SIGNAL_STRENGTH + DOUBLE_CHEST_SLOTS) // DOUBLE_CHEST_SLOTS
    for chest_index in range(chest_count):
        first = chest_index * DOUBLE_CHEST_SLOTS
        last = min(first + DOUBLE_CHEST_SLOTS - 1, MAX_SIGNAL_STRENGTH)
        split = min(first + BARREL_SLOTS, last + 1)
        schematic.setBlock(
            (0, chest_index, 0),
            _chest_block(split, last, first, last, "left"),
        )
        schematic.setBlock(
            (1, chest_index, 0),
            _chest_block(first, split - 1, first, last, "right"),
        )
        schematic.setBlock((0, chest_index, -1), _range_sign(first, last))
    return schematic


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
) -> mcschematic.MCSchematic:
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


def _save_rom(
    output_dir: Path,
    stem: str,
    program: StackedRamProgram,
    manifest: dict[str, object],
) -> tuple[Path, Path]:
    schematic = build_paste_ready_schematic(program)
    schematic_path = output_dir / f"{stem}.schem"
    schematic.save(
        str(output_dir), schematic_path.stem, mcschematic.Version.JE_1_21_5
    )
    bounds_min, _ = schematic.getStructure().getBounds()
    manifest["paste_origin"] = _paste_manifest(bounds_min, program)
    manifest_path = output_dir / f"{stem}.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="ascii"
    )
    return schematic_path, manifest_path


def save_validation_rom(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "validation_rom",
        validation_program(),
        validation_manifest(),
    )


def save_three_slice_single_layer_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "three_slice_single_layer_debug",
        three_slice_single_layer_program(),
        three_slice_single_layer_manifest(),
    )


def save_three_slice_two_layer_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "three_slice_two_layer_debug",
        three_slice_two_layer_program(),
        three_slice_two_layer_manifest(),
    )


def save_three_slice_sparse_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "three_slice_sparse_debug",
        three_slice_sparse_program(),
        three_slice_sparse_manifest(),
    )


def save_three_slice_four_layer_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "three_slice_four_layer_debug",
        three_slice_four_layer_program(),
        three_slice_four_layer_manifest(),
    )


def save_three_slice_final_handoff_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "three_slice_final_handoff_debug",
        three_slice_final_handoff_program(),
        three_slice_final_handoff_manifest(),
    )


def save_three_slice_padded_handoff_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "three_slice_padded_handoff_debug",
        three_slice_padded_handoff_program(),
        three_slice_padded_handoff_manifest(),
    )


def save_single_slice_binary_activation_debug(
    output_dir: Path,
) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "single_slice_binary_activation_debug",
        single_slice_binary_activation_program(),
        single_slice_binary_activation_manifest(),
    )


def save_single_slice_multilayer_binary_debug(
    output_dir: Path,
) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "single_slice_multilayer_binary_debug",
        single_slice_multilayer_binary_program(),
        single_slice_multilayer_binary_manifest(),
    )


def save_two_slice_extremes_debug(output_dir: Path) -> tuple[Path, Path]:
    return _save_rom(
        output_dir,
        "two_slice_extremes_debug",
        two_slice_extremes_program(),
        two_slice_extremes_manifest(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/hardware_debug")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    barrels = build_barrel_library()
    barrels.save(
        str(args.output_dir),
        "high_signal_barrels",
        mcschematic.Version.JE_1_21_5,
    )
    schematic, manifest = save_validation_rom(args.output_dir)
    probe_schematic, probe_manifest = save_three_slice_single_layer_debug(
        args.output_dir
    )
    two_layer_schematic, two_layer_manifest = save_three_slice_two_layer_debug(
        args.output_dir
    )
    sparse_schematic, sparse_manifest = save_three_slice_sparse_debug(
        args.output_dir
    )
    four_layer_schematic, four_layer_manifest = save_three_slice_four_layer_debug(
        args.output_dir
    )
    handoff_schematic, handoff_manifest = save_three_slice_final_handoff_debug(
        args.output_dir
    )
    padded_schematic, padded_manifest = save_three_slice_padded_handoff_debug(
        args.output_dir
    )
    binary_schematic, binary_manifest = save_single_slice_binary_activation_debug(
        args.output_dir
    )
    multilayer_schematic, multilayer_manifest = (
        save_single_slice_multilayer_binary_debug(args.output_dir)
    )
    extremes_schematic, extremes_manifest = save_two_slice_extremes_debug(
        args.output_dir
    )
    print(args.output_dir / "high_signal_barrels.schem")
    print(schematic)
    print(manifest)
    print(probe_schematic)
    print(probe_manifest)
    print(two_layer_schematic)
    print(two_layer_manifest)
    print(sparse_schematic)
    print(sparse_manifest)
    print(four_layer_schematic)
    print(four_layer_manifest)
    print(handoff_schematic)
    print(handoff_manifest)
    print(padded_schematic)
    print(padded_manifest)
    print(binary_schematic)
    print(binary_manifest)
    print(multilayer_schematic)
    print(multilayer_manifest)
    print(extremes_schematic)
    print(extremes_manifest)


if __name__ == "__main__":
    main()
