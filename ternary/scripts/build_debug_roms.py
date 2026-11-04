"""Build the canonical validation ROM and high-signal barrel library."""

from __future__ import annotations

import argparse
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
from mcnn.rom_schematic import build_paste_ready_schematic, save_rom


DOUBLE_CHEST_SLOTS = 2 * BARREL_SLOTS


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


def save_validation_rom(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "validation_rom",
        validation_program(),
        validation_manifest(),
    )


def save_three_slice_single_layer_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "three_slice_single_layer_debug",
        three_slice_single_layer_program(),
        three_slice_single_layer_manifest(),
    )


def save_three_slice_two_layer_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "three_slice_two_layer_debug",
        three_slice_two_layer_program(),
        three_slice_two_layer_manifest(),
    )


def save_three_slice_sparse_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "three_slice_sparse_debug",
        three_slice_sparse_program(),
        three_slice_sparse_manifest(),
    )


def save_three_slice_four_layer_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "three_slice_four_layer_debug",
        three_slice_four_layer_program(),
        three_slice_four_layer_manifest(),
    )


def save_three_slice_final_handoff_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "three_slice_final_handoff_debug",
        three_slice_final_handoff_program(),
        three_slice_final_handoff_manifest(),
    )


def save_three_slice_padded_handoff_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "three_slice_padded_handoff_debug",
        three_slice_padded_handoff_program(),
        three_slice_padded_handoff_manifest(),
    )


def save_single_slice_binary_activation_debug(
    output_dir: Path,
) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "single_slice_binary_activation_debug",
        single_slice_binary_activation_program(),
        single_slice_binary_activation_manifest(),
    )


def save_single_slice_multilayer_binary_debug(
    output_dir: Path,
) -> tuple[Path, Path]:
    return save_rom(
        output_dir,
        "single_slice_multilayer_binary_debug",
        single_slice_multilayer_binary_program(),
        single_slice_multilayer_binary_manifest(),
    )


def save_two_slice_extremes_debug(output_dir: Path) -> tuple[Path, Path]:
    return save_rom(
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
