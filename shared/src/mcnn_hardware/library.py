"""Shared library of calibrated barrels, grouped into labelled double chests."""

from __future__ import annotations

import argparse
from pathlib import Path

import mcschematic

from .high_signal import BARREL_SLOTS, MAX_SIGNAL_STRENGTH, barrel_item

DOUBLE_CHEST_SLOTS = 2 * BARREL_SLOTS


def _chest_block(
    first: int,
    last: int,
    range_first: int,
    range_last: int,
    chest_type: str,
) -> str:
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
        'front_text:{color:"black",has_glowing_text:0b,'
        f"messages:['Signals','{first:04d}-{last:04d}','','']}}"
        ',back_text:{color:"black",has_glowing_text:0b,'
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


def save_barrel_library(path: str | Path) -> Path:
    output = Path(path).with_suffix(".schem")
    schematic = build_barrel_library()
    output.parent.mkdir(parents=True, exist_ok=True)
    schematic.save(str(output.parent), output.stem, mcschematic.Version.JE_1_21_5)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(save_barrel_library(args.output))


if __name__ == "__main__":
    main()
