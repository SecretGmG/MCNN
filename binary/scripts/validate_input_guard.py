"""Validate the production guard in an already-running disposable local server.

Minecraft 1.21.11, RCON, localhost binding, level-name=world and an accepted
EULA are required. This clears its test region and installs a test datapack.
The runner never starts/downloads a server or accepts legal terms.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import socket
import struct
import time
from collections import defaultdict
from pathlib import Path

import mcschematic
import nbtlib

from mcnn_binary.hardware import write_manifest
from mcnn_binary.v2.input_guard import build_input_guard
from mcnn_binary.v2.input_screen import build_input_screen
from scripts.build_ordered_stack import build


class Rcon:
    def __init__(self, password, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.sock.settimeout(15)
        self.sequence = 0
        self.send(3, password)
        ident, _, _ = self.receive()
        if ident == -1:
            raise RuntimeError("Local RCON authentication failed")

    def read(self, length):
        result = b""
        while len(result) < length:
            part = self.sock.recv(length - len(result))
            if not part:
                raise EOFError("RCON disconnected")
            result += part
        return result

    def receive(self):
        size = struct.unpack("<i", self.read(4))[0]
        packet = self.read(size)
        ident, kind = struct.unpack("<ii", packet[:8])
        return ident, kind, packet[8:-2].decode()

    def send(self, kind, text):
        self.sequence += 1
        body = struct.pack("<ii", self.sequence, kind) + text.encode() + b"\0\0"
        self.sock.sendall(struct.pack("<i", len(body)) + body)

    def command(self, text):
        self.send(2, text)
        while True:
            ident, _, result = self.receive()
            if ident == self.sequence:
                return result


def fixture(width, guard_only, grid):
    guard = build_input_guard(width)
    if width == 8 and not guard_only:
        schematic, manifest = build(input_guard=True)
    else:
        schematic = mcschematic.MCSchematic()
        for p, state in guard.blocks.items():
            schematic.setBlock(p, state)
        for i in range(width):
            z = 2 if i % 2 == 0 else 4
            schematic.setBlock((i ^ 1, -1, z), "minecraft:cyan_concrete")
            schematic.setBlock(
                (i, -1, z),
                f"minecraft:redstone_wall_torch[facing={'west' if i % 2 == 0 else 'east'},lit=false]",
            )
        manifest = {"sizes": [width], "input_guard": guard.manifest()}
    targets = []
    screen = None
    if grid:
        screen = build_input_screen(
            *grid, guard, surrounding_block=schematic.getBlockDataAt
        )
        for p, state in screen.blocks.items():
            if schematic.getBlockDataAt(p) != "minecraft:air":
                raise ValueError(f"Screen overlap at {p}")
            schematic.setBlock(p, state)
        by_lane = {pixel.lane: pixel for pixel in screen.pixels}
        targets = [by_lane[i].position for i in range(width)]
        manifest["input_screen"] = screen.manifest()
    else:
        for p in guard.ports:
            x, y, z = p.data
            schematic.setBlock(
                (x, y, z - 1), "minecraft:waxed_copper_bulb[lit=true,powered=false]"
            )
            schematic.setBlock(
                p.data,
                "minecraft:comparator[facing=north,mode=compare,powered=true]{OutputSignal:15}",
            )
            targets.append((x, y, z - 1))
    return schematic, manifest, guard, screen, targets


def prepare(root, width, guard_only, grid, requested_cases=None):
    schematic, manifest, guard, screen, targets = fixture(width, guard_only, grid)
    pack = root / "world/datapacks/guard_validation"
    folder = pack / "data/guard_validation/function"
    folder.mkdir(parents=True, exist_ok=True)
    (pack / "pack.mcmeta").write_text(
        json.dumps(
            {
                "pack": {
                    "description": "MCNN guard validation",
                    "min_format": [94, 1],
                    "max_format": [94, 1],
                }
            }
        )
    )

    def xyz(p):
        return f"{p[0]} {p[1] + 80} {p[2]}"

    clear = []
    for x in range(-8, width + 9, 8):
        clear.append(f"fill {x} 65 -32 {x + 7} 112 40 minecraft:air strict")
    (folder / "paste.mcfunction").write_text(
        "\n".join(
            clear
            + [
                f"setblock {xyz(p)} {schematic.getBlockDataAt(p)} strict"
                for p in sorted(schematic.getStructure().getBlockStates())
            ]
        )
        + "\n"
    )
    selected = (
        list(range(width))
        if width <= 8
        else sorted({0, 1, 2, 3, width // 2, width // 2 + 1, width - 2, width - 1})
    )
    probes = {
        "input": [
            ((i, -1, 2 if i % 2 == 0 else 4), "minecraft:redstone_wall_torch[lit=true]")
            for i in selected
        ],
        "data": [
            (guard.ports[i].data, f"minecraft:comparator[powered={str(bool(screen)).lower()}]")
            for i in selected
        ],
        "clock": [(guard.clock, "minecraft:comparator[powered=true]")],
        "first": [
            (tuple(p), "minecraft:comparator[powered=true]")
            for p in manifest.get("taps", [])
        ],
        "terminal": [
            (tuple(lane["terminal_bulb"]), "minecraft:waxed_copper_bulb[lit=true]")
            for lane in manifest.get("handoff", {}).get("lanes", [])
        ],
        "bulbs": [
            (p, "minecraft:waxed_copper_bulb[lit=true]")
            for p in sorted(schematic.getStructure().getBlockStates())
            if p[1] >= -3 and p[2] >= 7 and "copper_bulb" in schematic.getBlockDataAt(p)
        ],
    }
    lines = []
    for name, sites in probes.items():
        lines.append(f"scoreboard players set #{name} guard_validation 0")
        for i, (p, state) in enumerate(sites):
            lines.append(
                f"execute if block {xyz(p)} {state} run scoreboard players add #{name} guard_validation {1 << i}"
            )
        lines.append(
            f"execute store result storage guard_validation:trace sample.{name} int 1 run scoreboard players get #{name} guard_validation"
        )
    lines += [
        "execute store result storage guard_validation:trace sample.tick int 1 run scoreboard players get #t guard_validation",
        "data modify storage guard_validation:trace frames append from storage guard_validation:trace sample",
    ]
    (folder / "probe.mcfunction").write_text("\n".join(lines) + "\n")

    def switch(on):
        x, y, z = guard.run_switch
        return [
            f"setblock {xyz((x, y, z))} minecraft:lever[face=wall,facing=west,powered={str(on).lower()}]",
            f"setblock {xyz((x + 1, y, z))} minecraft:air strict",
            f"setblock {xyz((x + 1, y, z))} minecraft:cyan_concrete",
        ]

    def draw(values):
        return [
            f"setblock {xyz(targets[i])} "
            + ("minecraft:cyan_concrete" if bit else "minecraft:air")
            if screen
            else f"setblock {xyz(targets[i])} minecraft:waxed_copper_bulb[lit={str(not bit).lower()},powered=false]"
            for i, bit in enumerate(values)
        ]

    cases = {}
    names = [
        "idle",
        "ones",
        "preloaded",
        "alternating",
        *[f"spam{i}" for i in range(5)],
        "sustained",
        "staggered",
        "restarts",
        "isolation",
    ]
    for name in requested_cases or names:
        events = defaultdict(list)
        total = max(800, 2 * width + 500)
        seed = int(name[-1]) if name.startswith("spam") else 0
        rng = random.Random(seed)
        if name == "restarts":
            total = 3600 + 2 * width
            for cycle in range(10):
                events[20 + 300 * cycle] += switch(True)
                events[200 + 300 * cycle + cycle % 5] += switch(False)
                for t in range(50 + 300 * cycle, 260 + 300 * cycle, 5 if screen else 1):
                    events[t] += draw([rng.randrange(2) for _ in range(width)])
        elif name in ("sustained", "staggered"):
            total = 4200 + 2 * width
            events[20] += switch(True)
            events[3500] += switch(False)
            for i in range(width):
                shift = (
                    (4 + 2 * (i // 2 if i % 2 == 0 else width + 4 - i // 2)) % 5
                    if name == "staggered"
                    else 0
                )
                for frame, t in enumerate(range(150 + shift, 3500, 5)):
                    values = [0] * width
                    values[i] = frame % 2
                    events[t].append(draw(values)[i])
        elif name == "isolation":
            stop = 150 + 25 * len(selected) + 150
            total = stop + 2 * width + 400
            events[20] += switch(True)
            events[stop] += switch(False)
            for slot, i in enumerate(selected):
                values = [0] * width
                values[i] = 1
                events[150 + slot * 25] += draw(values)
                events[160 + slot * 25] += draw([0] * width)
        else:
            events[20] += switch(True)
            events[350 + seed] += switch(False)
            if name in ("ones", "preloaded"):
                events[5 if name == "preloaded" else 150] += draw([1] * width)
            elif name == "alternating":
                for t in range(150, 350, 10):
                    events[t] += draw([((t - 150) // 10) % 2] * width)
            elif name.startswith("spam"):
                for t in range(150, 350 + seed, 5 if screen else 1):
                    events[t] += draw([rng.randrange(2) for _ in range(width)])
        case = folder / name
        case.mkdir(exist_ok=True)
        dispatch = []
        for tick, commands in sorted(events.items()):
            (case / f"e{tick}.mcfunction").write_text("\n".join(commands) + "\n")
            dispatch.append(
                f"execute if score #t guard_validation matches {tick} run function guard_validation:{name}/e{tick}"
            )
        (case / "tick.mcfunction").write_text(
            "\n".join(
                [
                    "scoreboard players add #t guard_validation 1",
                    *dispatch,
                    "function guard_validation:probe",
                    f"execute if score #t guard_validation matches ..{total - 1} run schedule function guard_validation:{name}/tick 1t replace",
                ]
            )
            + "\n"
        )
        (case / "start.mcfunction").write_text(
            "\n".join(
                [
                    "scoreboard players set #t guard_validation 0",
                    "data modify storage guard_validation:trace frames set value []",
                    "data modify storage guard_validation:trace sample set value {}",
                    f"schedule function guard_validation:{name}/tick 1t replace",
                ]
            )
            + "\n"
        )
        cases[name] = total
    return schematic, manifest, selected, probes, cases, screen


def edges(rows, key, bit):
    prev = 0
    result = []
    for row in rows:
        value = row[key] >> bit & 1
        if value != prev:
            result.append(row["tick"])
        prev = value
    return result


def run(args):
    props = dict(
        line.split("=", 1)
        for line in (args.server_dir / "server.properties").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )
    if (
        props.get("server-ip") != "127.0.0.1"
        or props.get("level-name", "world") != "world"
    ):
        raise ValueError("Use a disposable localhost server with level-name=world")
    schematic, manifest, selected, probes, cases, screen = prepare(
        args.server_dir, args.width, args.guard_only, args.screen, args.cases
    )
    output = args.output or args.server_dir / "guard_validation_results"
    output.mkdir(parents=True, exist_ok=True)
    write_manifest(output / "fixture.schem", manifest)
    (output / "probe_positions.json").write_text(
        json.dumps({"selected_neurons": selected, "sites": probes}, indent=2)
    )
    if args.prepare_only:
        return
    rcon = Rcon(props["rcon.password"], int(props.get("rcon.port", "25575")))

    def command(text):
        return rcon.command(text)

    def game_time():
        return int(re.search(r"\d+", command("time query gametime")).group())

    def step(count):
        target = game_time() + count
        command(f"tick step {count}")
        deadline = time.monotonic() + 60
        while game_time() < target:
            if time.monotonic() > deadline:
                raise TimeoutError("Minecraft tick step timed out")
            time.sleep(0.02)

    results = {}
    try:
        command("tick freeze")
        command("tick rate 1000")
        command(f"forceload add -16 -32 {args.width + 16} 48")
        command("scoreboard objectives add guard_validation dummy")
        command("reload")
        time.sleep(0.5)
        if "file/guard_validation" not in command("datapack list enabled"):
            command('datapack enable "file/guard_validation"')
            time.sleep(0.5)
        for case in args.cases:
            for other in cases:
                command(f"schedule clear guard_validation:{other}/tick")
            command("function guard_validation:paste")
            step(200)
            start = game_time()
            command(f"function guard_validation:{case}/start")
            step(cases[case] + 5)
            command("save-all flush")
            rows = nbtlib.load(
                args.server_dir / "world/data/command_storage_guard_validation.dat"
            ).unpack()["data"]["contents"]["trace"]["frames"]
            if len(rows) != cases[case]:
                raise RuntimeError(f"{case}: incomplete trace")
            if {row["clock"] for row in rows[100:300]} != {0, 1}:
                raise RuntimeError(f"{case}: clock never oscillated")
            with (output / f"{case}.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            errors = []
            if any(rows[0][key] for key in ("input", "first", "terminal", "bulbs")):
                errors.append("nonzero post-paste state before clock startup; no reset was applied")
            lanes = []
            for packed, i in enumerate(selected):
                es = edges(rows, "input", packed)
                intervals = [b - a for a, b in zip(es, es[1:])]
                phases = sorted({t % 5 for t in es})
                expected = (
                    4 + 2 * (i // 2 if i % 2 == 0 else args.width + 4 - i // 2)
                ) % 5
                if intervals and min(intervals) < 5:
                    errors.append(f"input {i}: transitions less than 5 GT apart")
                if phases and phases != [expected]:
                    errors.append(
                        f"input {i}: incorrect phase {phases}, expected {expected}"
                    )
                lanes.append(
                    {
                        "neuron": i,
                        "edges": len(es),
                        "phases_mod5": phases,
                        "minimum_interval_gt": min(intervals, default=None),
                    }
                )
            transfers = []
            for i, lane in enumerate(manifest.get("handoff", {}).get("lanes", [])):
                source = edges(rows, "first", lane["source"][1])
                terminal = edges(rows, "terminal", i)
                delays = sorted({b - a for a, b in zip(source, terminal)})
                if len(source) != len(terminal) or len(delays) > 1:
                    errors.append(f"handoff {i}: mismatched edges or delay")
                transfers.append(
                    {
                        "source_edges": len(source),
                        "terminal_edges": len(terminal),
                        "delay_gt": delays,
                    }
                )
            if any(rows[-1][key] for key in ("input", "first", "terminal", "bulbs")):
                errors.append("nonzero final state")
            if case != "idle" and not any(row["input"] for row in rows):
                errors.append("no input activation")
            if case == "idle" and not screen and any(row["input"] for row in rows):
                errors.append("blank inputs activated")
            if case in ("ones", "preloaded") and not screen:
                for packed, neuron in enumerate(selected):
                    if not any(row["input"] >> packed & 1 for row in rows):
                        errors.append(f"input {neuron}: held one never sampled")
            if case == "restarts" and args.width == 8:
                for cycle in range(10):
                    stop = 200 + 300 * cycle + cycle % 5
                    late = [
                        row
                        for row in rows
                        if stop + 100 <= row["tick"] < 320 + 300 * cycle
                    ]
                    if not late or any(
                        row[key]
                        for row in late
                        for key in ("input", "first", "terminal", "bulbs")
                    ):
                        errors.append(f"restart {cycle}: late off state not clear")
            if screen and case == "isolation":
                by_lane = {p.lane: p for p in screen.pixels}
                for packed, i in enumerate(selected):
                    delay = 2 * by_lane[i].delay_rt + 1
                    expected = [150 + packed * 25 + delay, 160 + packed * 25 + delay]
                    if edges(rows, "data", packed) != expected:
                        errors.append(f"screen {i}: wrong data timing/isolation")
            results[case] = {
                "status": "failed" if errors else "passed",
                "errors": errors,
                "samples": len(rows),
                "start_game_time": start,
                "final": rows[-1],
                "inputs": lanes,
                "handoffs": transfers,
            }
            print(case, results[case]["status"], errors, flush=True)
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        if any(result["errors"] for result in results.values()):
            raise RuntimeError("Guard validation failed; inspect saved traces")
    finally:
        if args.stop_server:
            command("stop")
        else:
            command("tick freeze")
            command("tick rate 20")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--guard-only", action="store_true")
    parser.add_argument("--screen", nargs=2, type=int, metavar=("ROWS", "COLUMNS"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--stop-server", action="store_true")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[
            "idle",
            "ones",
            "preloaded",
            "alternating",
            *[f"spam{i}" for i in range(5)],
            "sustained",
            "staggered",
            "restarts",
            "isolation",
        ],
        default=[
            "idle",
            "ones",
            "preloaded",
            "alternating",
            *[f"spam{i}" for i in range(5)],
            "staggered",
            "restarts",
        ],
    )
    args = parser.parse_args()
    if args.width != 8 and not args.guard_only:
        parser.error("--guard-only is required for widths other than 8")
    run(args)


if __name__ == "__main__":
    main()
