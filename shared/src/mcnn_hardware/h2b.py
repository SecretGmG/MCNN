"""Expand the supplied h2b comparator cell into a full 30-bit decoder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from importlib.resources import as_file, files
from pathlib import Path

import mcschematic
import nbtlib

from .bookshelf import MAX_BOOKSHELF_SIGNAL, bookshelf_block

REFERENCE = "templates/h2b.schem"


def load_reference() -> mcschematic.MCSchematic:
    with as_file(files("mcnn_hardware").joinpath(REFERENCE)) as path:
        reference = mcschematic.MCSchematic(str(path))
    minimum, _ = reference.getStructure().getBounds()
    reference.getStructure().translate(tuple(-v for v in minimum))
    return reference


def reference_constants() -> list[dict]:
    schematic = load_reference()
    rows = []
    for index in range(4):
        signals = []
        for position in ((4 * index, 1, 0), (4 * index + 1, 1, 2)):
            data = nbtlib.parse_nbt(
                "{" + schematic.getBlockDataAt(position).split("{", 1)[1]
            )
            count = sum(int(item["count"]) for item in data["Items"])
            signals.append(0 if count == 0 else 1 + 14 * count // 27)
        power = signals[0] - 15
        if power <= 0 or power & (power - 1):
            raise ValueError("reference gate constant is not a power of two plus 15")
        bit = power.bit_length() - 1
        if bit != index + 4 or signals[1] != power + 15 * (index + 1):
            raise ValueError("reference constants do not match the inferred decoder")
        rows.append({"bit": bit, "gate": signals[0], "threshold": signals[1]})
    return rows


def limits(bits: int) -> tuple[int, int]:
    if type(bits) is not int or not 1 <= bits <= 30:
        raise ValueError("bits must be an integer in [1, 30]")
    maximum = (1 << bits) - 1
    raw_maximum = maximum + 15 * bits
    if raw_maximum > MAX_BOOKSHELF_SIGNAL:
        raise ValueError("compensated maximum exceeds positive i32")
    return maximum, raw_maximum


def conversion_trace(value: int, bits: int = 30) -> dict:
    maximum, raw = limits(bits)
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"value must be an integer in [0, {maximum}]")
    residual = raw - value
    stages = []
    outputs = [0] * bits
    for bit in reversed(range(bits)):
        threshold = (1 << bit) + 15 * (bit + 1)
        complement_bit = int(residual >= threshold)
        subtraction = 15 + complement_bit * (1 << bit)
        after = max(0, residual - subtraction)
        outputs[bit] = 1 - complement_bit
        stages.append(
            {
                "bit": bit,
                "input": residual,
                "threshold": threshold,
                "subtraction": subtraction,
                "residual": after,
                "torch_bit": outputs[bit],
            }
        )
        residual = after
    reconstructed = sum(bit << index for index, bit in enumerate(outputs))
    if reconstructed != value or residual != 0:
        raise AssertionError("decoder trace disagrees with input")
    return {
        "input": value,
        "bits_lsb_first": outputs,
        "reconstructed": reconstructed,
        "final_residual": residual,
        "stages_msb_first": stages,
    }


def _idle(state: str) -> str:
    state = re.sub(r"powered=true", "powered=false", state)
    return re.sub(r"(?<=[,\[])power=\d+", "power=0", state)


def _sign(lines: list[str], facing: str = "north") -> str:
    messages = ",".join(json.dumps(line) for line in lines)
    return (
        f"minecraft:oak_wall_sign[facing={facing},waterlogged=false]{{"
        'front_text:{color:"black",has_glowing_text:0b,'
        f"messages:[{messages}]}},"
        'back_text:{color:"black",has_glowing_text:0b,messages:["","","",""]},is_waxed:0b}'
    )


def build_converter(bits: int = 30, value: int = 0) -> mcschematic.MCSchematic:
    _, raw = limits(bits)
    conversion_trace(value, bits)
    reference_constants()  # Check the interpretation against the actual source NBT.
    reference = load_reference()
    schematic = mcschematic.MCSchematic()
    end = 4 * bits
    # Explicit air preserves isolation, including the unused final comparator's
    # east input. Paste WITH air to avoid reading an old block in that position.
    for x in range(end + 3):
        for y in range(3):
            for z in range(-1, 4):
                schematic.setBlock((x, y, z), "minecraft:air")
    template = [
        (p, _idle(reference.getBlockStateAt(p)))
        for p in reference.getStructure().getBlockStates()
        if 0 <= p[0] < 4
    ]
    for bit in range(bits):
        x = 4 * bit
        for (dx, y, z), state in template:
            if (dx, y, z) in ((0, 1, 0), (1, 1, 2)):
                continue
            if bit == bits - 1 and (dx, y, z) == (3, 2, 1):
                continue  # Match the source's last cell, which has no next dust bus.
            schematic.setBlock((x + dx, y, z), state)
        schematic.setBlock((x, 1, 0), bookshelf_block((1 << bit) + 15))
        schematic.setBlock((x + 1, 1, 2), bookshelf_block((1 << bit) + 15 * (bit + 1)))
        schematic.setBlock(
            (x, 1, -1), _sign([f"bit {bit}", f"2^{bit}", str(1 << bit), "torch output"])
        )
    # Preserve the original maximum-minus-input preparation cell.
    for p in reference.getStructure().getBlockStates():
        if p[0] >= 16 and reference.getBlockStateAt(p) != "minecraft:air":
            if p in ((16, 1, 1), (17, 1, 3)):
                continue
            schematic.setBlock(
                (end + p[0] - 16, p[1], p[2]), _idle(reference.getBlockStateAt(p))
            )
    schematic.setBlock((end, 1, 1), bookshelf_block(value))
    schematic.setBlock((end + 1, 1, 3), bookshelf_block(raw))
    schematic.setBlock(
        (end, 1, 0),
        _sign(["VALUE INPUT", "0 ..", str((1 << bits) - 1), f"{bits} bits"]),
    )
    schematic.setBlock(
        (end + 2, 1, 3),
        _sign(["FIXED MAX", str(raw), "includes", f"+{15 * bits} overhead"], "east"),
    )
    # Anchor WorldEdit's paste origin on the input bookshelf.
    schematic.getStructure().translate((-end, -1, -1))
    return schematic


def validation_values(bits: int) -> tuple[int, ...]:
    maximum, _ = limits(bits)
    values = {0, maximum, maximum // 3, 2 * maximum // 3}
    for bit in range(bits + 1):
        values.update(
            v for offset in range(-16, 17) if 0 <= (v := (1 << bit) + offset) <= maximum
        )
    rng = random.Random(305)
    values.update(rng.randrange(maximum + 1) for _ in range(2048))
    return tuple(sorted(values))


def save_converter(
    path: str | Path, bits: int = 30, value: int = 0
) -> tuple[Path, Path, Path]:
    maximum, raw = limits(bits)
    schematic = build_converter(bits, value)
    path = Path(path).with_suffix(".schem")
    path.parent.mkdir(parents=True, exist_ok=True)
    schematic.save(str(path.parent), path.stem, mcschematic.Version.JE_1_21_5)
    values = validation_values(bits)
    csv_path = path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["input", "binary_msb_first", "final_residual"])
        for candidate in values:
            trace = conversion_trace(candidate, bits)
            writer.writerow(
                [candidate, format(candidate, f"0{bits}b"), trace["final_residual"]]
            )
    source = files("mcnn_hardware").joinpath(REFERENCE).read_bytes()
    manifest = {
        "format": "mcnn.h2b.v1",
        "bits": bits,
        "input_range": [0, maximum],
        "initial_input": value,
        "input_bookshelf": [0, 0, 0],
        "set_input": "last_interacted_slot = value - 1; zero uses -1",
        "fixed_maximum_bookshelf": [1, 0, 2],
        "fixed_maximum": raw,
        "required_zero_air_input": [2, 0, 1],
        "overhead": 15 * bits,
        "paste_origin": "input bookshelf at (0,0,0); paste with air",
        "bounds": schematic.getStructure().getBounds(),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_constants": reference_constants(),
        "outputs": [
            {
                "bit": bit,
                "weight": 1 << bit,
                "torch": [4 * bit + 1 - 4 * bits, 0, 0],
                "gate_constant": (1 << bit) + 15,
                "threshold_constant": (1 << bit) + 15 * (bit + 1),
            }
            for bit in range(bits)
        ],
        "validation_count": len(values),
        "validation": "Arithmetic and NBT checked; actual redstone timing requires in-game testing.",
        "trace_examples": [
            conversion_trace(v, bits)
            for v in sorted({0, maximum, min(1, maximum), 1 << (bits - 1)})
        ],
    }
    manifest_path = path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path, manifest_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=30)
    parser.add_argument("--value", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in save_converter(args.output, args.bits, args.value):
        print(path)


if __name__ == "__main__":
    main()
