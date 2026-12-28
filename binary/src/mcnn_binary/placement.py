"""Place a canonical snake and its manifest together, before WorldEdit serialization."""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256

# The supplied clock-end reference interchanges the X and Z axes. A quarter
# turn alone would put the output on the opposite side of the screen.
_AXES = {
    "east": ("east", "south"),
    "north": ("north", "east"),
    "west": ("west", "north"),
    "south": ("south", "east"),
}
FACINGS = tuple(_AXES)
_OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
REFERENCE_LEVER = (-13, -25, -6)


def orient_state(state, directions):
    block, sep, tail = state.partition("[")
    if not sep or "{" in block:
        return state
    properties, end, nbt = tail.partition("]")
    fields = []
    for field in properties.split(","):
        key, value = field.split("=")
        if key == "facing":
            value = directions.get(value, value)
        if (
            key == "axis"
            and value in ("x", "z")
            and directions["east"] in ("north", "south")
        ):
            value = "z" if value == "x" else "x"
        if key == "shape":
            if value.startswith("ascending_"):
                value = "ascending_" + directions[value.removeprefix("ascending_")]
            elif value in ("east_west", "north_south"):
                along_x = directions[value.split("_")[0]] in ("east", "west")
                value = "east_west" if along_x else "north_south"
            elif value != "straight":
                raise ValueError(f"Unsupported shape in snake placement: {state}")
        if (
            directions["east"] == "south"
            and directions["south"] == "east"
            and key in ("hinge", "type")
            and value in ("left", "right")
        ):
            value = "right" if value == "left" else "left"
        fields.append(f"{directions.get(key, key)}={value}")
    return block + sep + ",".join(fields) + end + nbt


def place(blocks, info, facing):
    """Transform the output of assemble, including taps and all external ports."""
    if facing not in FACINGS:
        raise ValueError(f"Unknown screen facing {facing!r}")
    east, south = _AXES[facing]
    directions = dict(
        east=east, south=south, north=_OPPOSITE[south], west=_OPPOSITE[east]
    )

    def axes(p):
        x, y, z = p
        return {
            "east": (x, y, z),
            "north": (z, y, -x),
            "south": (z, y, x),
            "west": (-x, y, -z),
        }[facing]

    offset = (0, 0, 0)
    if facing == "south" and "switch" in info:
        offset = tuple(
            a - b for a, b in zip(REFERENCE_LEVER, axes(info["switch"]), strict=True)
        )

    def point(p):
        return tuple(a + b for a, b in zip(axes(p), offset, strict=True))

    if facing != "east":

        @lru_cache(maxsize=1024)
        def state(s):
            return orient_state(s, directions)

        blocks = {point(p): state(s) for p, s in blocks.items()}
        for name in ("inputs", "buttons", "data_sockets", "analog_outputs"):
            if name in info:
                info[name] = [point(p) for p in info[name]]
        for name in ("outputs", "probes", "analog_taps"):
            if name in info:
                info[name] = [[point(p) for p in row] for row in info[name]]
        if "argmax" in info:
            for name in ("index", "maximum"):
                info["argmax"][name] = point(info["argmax"][name])
        for route in info["routes"]:
            for lane in route["lanes"]:
                for key in ("source", "probe", "terminal"):
                    lane[key] = point(lane[key])
        if "input_guard" in info:
            guard = info["input_guard"]
            gate = point(info["switch"])
            info["switch"] = guard["run_switch"] = gate
            info["clock"] = guard["clock_output"] = point(info["clock"])
            for port in guard["ports"]:
                for key in ("input_block", "data", "output"):
                    port[key] = point(port[key])
        if "input_screen" in info:
            screen = info["input_screen"]
            screen["pixel_on"] = screen["pixel_on"].replace(
                "east-facing", f"{facing}-facing"
            )
            for pixel in screen["pixels"]:
                for key in ("position", "terminal_bulb"):
                    pixel[key] = point(pixel[key])
    info["facing"] = facing
    info["first_tower"] = point((0, 0, 0))
    info["output_phases_gt"] = [2 * i for i in range(info["sizes"][-1])]
    # A layout ID describes wiring, not model parameters or comparator caches.
    keys = (
        "sizes",
        "orders",
        "inputs",
        "probes",
        "outputs",
        "analog_outputs",
        "argmax",
        "display",
        "switch",
        "facing",
        "pitch",
        "handoff",
    )
    layout = {k: info[k] for k in keys if k in info}
    info["layout_id"] = (
        "snake-v1-"
        + sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:16]
    )
    return blocks, info
