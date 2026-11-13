"""Dense small constants, power-of-two boundary probes, and sparse large values."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mcschematic

from .bookshelf import MAX_BOOKSHELF_SIGNAL, bookshelf_item
from .high_signal import BARREL_SLOTS

VALUES_PER_CHEST_PAIR = 2 * BARREL_SLOTS
MAX_LIBRARY_VALUES = 2024


def library_values() -> tuple[int, ...]:
    """0..1024; every in-range 2**k +/-16; 14 probes per doubling interval."""
    values = set(range(1025))
    for exponent in range(32):
        values.update(
            value
            for offset in range(-16, 17)
            if 0 <= (value := (1 << exponent) + offset) <= MAX_BOOKSHELF_SIGNAL
        )
    for exponent in range(10, 31):
        base = 1 << exponent
        # Equal fractional positions per octave: absolute spacing doubles with k.
        values.update(base + base * numerator // 15 for numerator in range(1, 15))
    if len(values) > MAX_LIBRARY_VALUES:
        raise ValueError("bookshelf value selection exceeds the library budget")
    return tuple(sorted(values))


def _chest(values: tuple[int, ...], first: int, last: int, side: str) -> str:
    items = ",".join(bookshelf_item(value, slot) for slot, value in enumerate(values))
    return (
        f"minecraft:chest[facing=north,type={side},waterlogged=false]{{"
        f'CustomName:{{text:"Signals {first}-{last}",italic:0b}},Items:[{items}]'
        "}"
    )


def build_bookshelf_library() -> mcschematic.MCSchematic:
    values = library_values()
    schematic = mcschematic.MCSchematic()
    for row, start in enumerate(range(0, len(values), VALUES_PER_CHEST_PAIR)):
        group = values[start : start + VALUES_PER_CHEST_PAIR]
        schematic.setBlock(
            (0, row, 0), _chest(group[BARREL_SLOTS:], group[0], group[-1], "left")
        )
        schematic.setBlock(
            (1, row, 0), _chest(group[:BARREL_SLOTS], group[0], group[-1], "right")
        )
        # Large decimal endpoints each get a full sign line, rather than one
        # truncated range spanning up to 21 characters.
        schematic.setBlock(
            (0, row, -1),
            (
                "minecraft:oak_wall_sign[facing=north,waterlogged=false]{"
                'front_text:{color:"black",has_glowing_text:0b,'
                f'messages:["Strengths","{group[0]}","{group[-1]}","{len(group)} items"]}},'
                'back_text:{color:"black",has_glowing_text:0b,messages:["","","",""]},'
                "is_waxed:0b}"
            ),
        )
    return schematic


def save_bookshelf_library(path: str | Path) -> tuple[Path, Path, Path]:
    path = Path(path).with_suffix(".schem")
    values = library_values()
    schematic = build_bookshelf_library()
    path.parent.mkdir(parents=True, exist_ok=True)
    schematic.save(str(path.parent), path.stem, mcschematic.Version.JE_1_21_5)
    csv_path = path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["signal", "last_interacted_slot", "chest_x", "chest_y", "chest_z", "slot"]
        )
        for index, signal in enumerate(values):
            row, local = divmod(index, VALUES_PER_CHEST_PAIR)
            writer.writerow(
                [
                    signal,
                    signal - 1,
                    1 if local < BARREL_SLOTS else 0,
                    row,
                    0,
                    local % BARREL_SLOTS,
                ]
            )
    manifest = {
        "format": "mcnn.bookshelf_library.v1",
        "minecraft_version": "Java 1.21.5",
        "item_count": len(values),
        "double_chest_count": (len(values) + VALUES_PER_CHEST_PAIR - 1)
        // VALUES_PER_CHEST_PAIR,
        "value_budget": MAX_LIBRARY_VALUES,
        "maximum_signal": MAX_BOOKSHELF_SIGNAL,
        "dense_range": [0, 1024],
        "power_of_two_exponents": [0, 31],
        "power_of_two_offsets": [-16, 16],
        "boundary_policy": "Keep nonnegative strengths up to 2**31-1; omit values outside that range.",
        "sparse_sampling": "14 equally spaced integer probes per [2**k, 2**(k+1)) for k=10..30.",
        "paste_origin": [0, 0, 0],
        "bounds": schematic.getStructure().getBounds(),
        "values": values,
        "usage": "Take the named item from a chest and place it. Reading it should give the named strength. Inserting or removing books overwrites the programmed slot.",
        "verification": "NBT and schematic roundtrip checked; in-game output and placement need verification.",
    }
    manifest_path = path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path, csv_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in save_bookshelf_library(args.output):
        print(path)


if __name__ == "__main__":
    main()
