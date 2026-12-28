"""Block states and schematic output shared by both binary layouts."""

from __future__ import annotations

import json
from collections.abc import Callable, Container
from pathlib import Path

import mcschematic
import nbtlib

Position = tuple[int, int, int]
GRAY = "minecraft:light_gray_concrete"
LIGHT_BLUE = "minecraft:light_blue_concrete"
GREEN = "minecraft:green_concrete"
DEFAULT_VERSION = mcschematic.Version.JE_1_21_5


def comparator(facing: str, *, subtract: bool = True, signal: int | None = None) -> str:
    mode = "subtract" if subtract else "compare"
    powered = str(signal is not None and signal > 0).lower()
    state = f"minecraft:comparator[facing={facing},mode={mode},powered={powered}]"
    return state if signal is None else f"{state}{{OutputSignal:{signal}}}"


def wall_torch(facing: str, *, lit: bool = True) -> str:
    return f"minecraft:redstone_wall_torch[facing={facing},lit={str(lit).lower()}]"


def repeater(facing: str, delay: int = 1, *, powered: bool = False) -> str:
    if not 1 <= delay <= 4:
        raise ValueError("repeater delay must be in [1, 4]")
    return (
        f"minecraft:repeater[delay={delay},facing={facing},locked=false,"
        f"powered={str(powered).lower()}]"
    )


def output_strength(state: str) -> int:
    """The signal stored in a comparator."""
    return int(state.split("OutputSignal:", 1)[1].split("}", 1)[0])


def redstone_wire(
    position: Position,
    power: int,
    *,
    wires: Container[Position],
    full: Container[Position],
    opaque: Container[Position],
    joins: Callable[[Position, tuple[int, int]], bool],
) -> str:
    """Dust in the shape vanilla gives it.

    ``full`` holds every full block and ``opaque`` those which cut dust.
    ``joins(q, d)`` tells whether the part at q, in direction d, attracts dust.
    """
    x, y, z = position
    sides = {"east": (1, 0), "north": (0, -1), "south": (0, 1), "west": (-1, 0)}
    shape = dict.fromkeys(sides, "none")
    for name, (dx, dz) in sides.items():
        q = x + dx, y, z + dz
        if q in full and (x, y + 1, z) not in opaque and (q[0], y + 1, q[2]) in wires:
            shape[name] = "up"
        elif (
            q in wires
            or joins(q, (dx, dz))
            or (q not in opaque and (q[0], y - 1, q[2]) in wires)
        ):
            shape[name] = "side"
    linked = [name for name, link in shape.items() if link != "none"]
    if not linked:
        shape = dict.fromkeys(sides, "side")
    elif len(linked) == 1:
        opposite = {"east": "west", "west": "east", "north": "south", "south": "north"}
        shape[opposite[linked[0]]] = "side"
    return (
        f"minecraft:redstone_wire[east={shape['east']},north={shape['north']},"
        f"power={power},south={shape['south']},west={shape['west']}]"
    )


def write_schematic(
    schematic: mcschematic.MCSchematic,
    path: str | Path,
    version: mcschematic.Version = DEFAULT_VERSION,
    *,
    paste_origin: Position | None = None,
) -> Path:
    path = Path(path).with_suffix(".schem")
    path.parent.mkdir(parents=True, exist_ok=True)
    schematic.save(str(path.parent), path.stem, version)
    if paste_origin is not None:
        minimum, _ = schematic.getStructure().getBounds()
        offset = tuple(a - b for a, b in zip(minimum, paste_origin, strict=True))
        # Sponge v2 stores the region minimum and WorldEdit stores the
        # difference from the clipboard origin. Use a clipboard origin at zero.
        document = nbtlib.load(path)
        document["Offset"] = nbtlib.IntArray(offset)
        metadata = document["Metadata"]
        for axis, value in zip("XYZ", offset, strict=True):
            metadata[f"WEOffset{axis}"] = nbtlib.Int(value)
        metadata["WorldEdit"] = nbtlib.Compound({"Offset": nbtlib.IntArray(offset)})
        document.save(path)
    return path


def write_manifest(schematic_path: Path, manifest: dict) -> Path:
    path = schematic_path.with_suffix(".manifest.json")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path
