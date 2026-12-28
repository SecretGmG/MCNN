"""Parallel MCNN compiler. Coordinates are local to a westbound wall until assembly."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mcschematic
from mcnn_hardware.bookshelf import bookshelf_block

from mcnn_binary.argmax import ROWS, build_argmax
from mcnn_binary.display import LATENCY_RT as DISPLAY_RT
from mcnn_binary.display import MAGENTA, add_display
from mcnn_binary.hardware import (
    GRAY,
    comparator,
    output_strength,
    repeater,
    write_manifest,
    write_schematic,
)
from mcnn_binary.placement import orient_state
from mcnn_binary.v2 import build_folded_layer
from mcnn_binary.v2.folded import LIME, YELLOW, _plan
from mcnn_binary.v2.input_guard import WHITE, GuardPort, InputGuard, build_input_guard
from mcnn_binary.v2.input_screen import build_input_screen

PITCH = 11
TORCH = "minecraft:redstone_torch[lit=true]"
AIR = "minecraft:air"


def mirror(state):
    # A straight rail keeps its axis under reflection.
    if "shape=east_west" in state:
        return state
    return state.replace("east", "@").replace("west", "east").replace("@", "west")


def phase(n, i):
    return (n - 1 - i) // 2 + 4 * (i % 2)


class SplitGuard(InputGuard):
    """Same screen-facing port contract as v2, no serial turnaround."""

    def manifest(self):
        return {
            "design": "controlled_zero_tick",
            "clock_output": self.clock,
            "run_switch": self.run_switch,
            "run_switch_powered_means": "running",
            "clock_period_gt": 5,
            "bank_offset_rt": 4,
            "ports": [
                {
                    "data": p.data,
                    "input_block": p.input_block,
                    "output": p.output,
                    "clock_tap_gt": p.clock_tap_gt,
                }
                for p in self.ports
            ],
        }


def guard(n):
    """Preserve the sampler, feed the two rails in parallel with a 4 RT offset."""
    original = build_input_guard(n)
    b = {}
    for (x, y, z), state in original.blocks.items():
        if x <= -3:
            b[n - x, y, z] = mirror(state)
        elif 0 <= x < n:
            if y == -10 and z in (3, 4) and "repeater" in state:
                state = repeater("east", powered=True)
            b[x, y, z] = state

    def put(x, z, state):
        assert (x, -10, z) not in b
        b[x, -10, z] = state
        if "repeater" in state or "wire" in state:
            b[x, -11, z] = WHITE

    # The comparator must drive a diode first. The short low pulse is
    # lost if we branch into a solid directly or stack the branch repeaters.
    put(n + 2, 3, repeater("east", powered=True))
    put(n + 1, 3, WHITE)
    put(n, 3, repeater("east", powered=True))
    put(n, 4, WHITE)
    put(n + 1, 5, WHITE)
    put(n, 6, WHITE)
    put(n, 7, repeater("south", powered=True))
    for z in (4, 6):
        put(n + 1, z, repeater("north", powered=True))
    for x, z, a, c, d, e, p in [
        (n + 1, 7, "none", "side", "side", "none", 15),
        (n + 1, 8, "none", "side", "none", "side", 14),
        (n, 8, "side", "side", "none", "none", 13),
    ]:
        put(
            x,
            z,
            f"minecraft:redstone_wire[east={a},north={c},south={d},west={e},power={p}]",
        )
    put(n, 5, repeater("south", powered=True))
    ports = tuple(
        GuardPort(p.data, p.output, 4 + 2 * phase(n, i))
        for i, p in enumerate(original.ports)
    )
    return SplitGuard(b, (n + 3, -10, 3), (n + 6, -9, 6), ports, ())


def route(n):
    """Route the turn in local coordinates before alternating the wall direction."""
    from mcnn_binary.rail_handoff import route as rail_route

    return rail_route(n)


def _row_plan(row, bias, y):
    shelves, source, turn = _plan(row, bias, y)
    fixed = [15] * len(shelves)
    off, on = (fixed, shelves) if y % 2 else (shelves, fixed)
    # Only the side operand needs headroom. If the rear operand clips,
    # then max(0, rear - side) was already zero.
    maxima = [max(x, z) for x, z in zip(off, on)]
    if source < sum(maxima[::2]):
        raise ValueError(f"Parallel accumulator can clip on row {y}")
    assert turn - sum(off[1::2]) - (source - sum(off[::2])) == bias
    assert [
        (a - b) * (-1 if i % 2 else 1) for i, (a, b) in enumerate(zip(on, off))
    ] == list(row)
    return off, source, turn


def wall(rows, biases, *, levers=False):
    """Build two matched chains ending in one subtraction."""
    base = build_folded_layer(rows, biases, observer_taps=True)
    width = len(rows[0])
    blocks = {}
    # A bare first wall retains the manual input course. Else the guard
    # or a preceding handoff supplies its own bottom course.
    # Move it two blocks right so the observer taps stay at their old locations.
    for x, y, z in base.schematic.getStructure().getBlockStates():
        if 0 <= x < width and 1 <= z <= 5 and (levers or y != -2):
            blocks[x + 2, y, z] = base.schematic.getBlockDataAt((x, y, z))

    def put(x, z, state):
        pos = (x, y, z)
        if pos in blocks:
            raise ValueError(f"Overlapping arithmetic at {pos}")
        blocks[pos] = state
        if state.startswith("minecraft:comparator"):
            below = blocks.setdefault((x, y - 1, z), GRAY if z in (0, 6) else YELLOW)
            assert below in (GRAY, YELLOW) or below.startswith(
                "minecraft:chiseled_bookshelf"
            )

    def gate(x, z, value, subtract=False):
        facing = "east" if z in (0, 6) else "north"
        put(x, z, comparator(facing, subtract=subtract, signal=value))

    for y, (row, bias) in enumerate(zip(rows, biases, strict=True)):
        off, source, turn = _row_plan(row, bias, y)
        parity = y % 2
        for bank, (z, acc) in enumerate(((0, source), (6, turn))):
            last = width - 2 + (bank ^ parity)
            put(last + 3, z, bookshelf_block(acc))
            for x in range(last, -1, -2):
                i = x ^ parity
                acc = max(0, acc - off[i])
                gate(x + 2, z, acc, True)
                put(x + 1, z, GRAY)
            if bank == 0:
                even = acc
            else:
                odd = acc
        end = 1 - parity
        if parity:
            gate(1, 0, even)
            put(0, 0, GRAY)
        stages = (1, 3, 5) if parity else (1, 2, 4, 5)
        for z in range(1, 6):
            if z in stages:
                gate(end, z, even)
            else:
                put(end, z, YELLOW)
        assert (end, y, 6) == base.outputs[y]
        gate(end, 6, max(0, odd - even), True)
        if not parity:
            put(0, 6, GRAY)

    return {(x - 2, y, z): state for (x, y, z), state in blocks.items()}


ACTIVATION_RT = 18


def readout(biases, gaps, current):
    """Continue along X within the wall's own width (z = 0..6).

    The margin leaves the wall on z = 6. Two comparators bring it to z = 4, one
    inward and one along X. Odd rows turn first to clear the row below. Then the
    threshold line passes the gap shelves on z = 6, and the count line runs
    beside it on z = 2.
    """
    taps = []
    outputs = []

    def add(x, z, block):
        p = x, y, z
        if p in current and current[p] != block:
            if current[p] in (GRAY, LIME) and block in (GRAY, LIME):
                return
            raise ValueError((p, current[p], block))
        current[p] = block
        if "comparator" in block or "repeater" in block:
            below = current.setdefault((x, y - 1, z), LIME)
            assert below in (GRAY, LIME) or "bookshelf" in below, (x, y, z, below)

    for y, (bias, row) in enumerate(zip(biases, gaps, strict=True)):
        if len(row) != 14:
            raise ValueError("Expected 14 threshold increments")
        x = -1 - y % 2
        taps.append([(x, y, 6)])
        residual = max(0, bias)
        turn, lane = (x - 1, 4) if y % 2 else (x - 3, 6)
        add(x - 1, 6, LIME)
        add(turn, lane, LIME)
        add(turn, 5, comparator("south", subtract=False, signal=residual))
        add(x - 2, lane, comparator("east", subtract=False, signal=residual))
        x -= 2
        strength = 0
        for gap in [*row, None]:
            add(x - 1, 4, LIME)
            add(x - 1, 3, repeater("south", powered=residual > 0))
            add(x - 1, 2, LIME)
            if residual:
                strength = 15
            x -= 2
            if gap is not None:
                residual = max(0, residual - gap)
                add(x, 6, bookshelf_block(gap))
                add(x, 5, comparator("south", subtract=False, signal=gap))
                add(x, 4, comparator("east", subtract=True, signal=residual))
                taps[-1].append((x, y, 4))
                add(x, 0, bookshelf_block(1))
                add(x, 1, comparator("north", subtract=False, signal=1))
                strength = max(0, strength - 1)
            add(x, 2, comparator("east", subtract=gap is not None, signal=strength))
        outputs.append((x, y, 2))
    return taps, outputs


def attach_argmax(outputs, current, *, display=False, mirrored=False):
    """Stand the tower in front of the outputs, on the previous wall's side.

    Returns the ports and latencies for the manifest.
    """
    tower = build_argmax([output_strength(current[p]) for p in outputs])
    if display:
        tower = add_display(tower, mirrored=mirrored)
    end, _, lane = outputs[0]
    # The tower's south is -X here and its east is -Z.
    turn = {"east": "north", "north": "east", "south": "west", "west": "south"}

    def point(p):
        across, y, away = p
        return end - away, y, lane - across

    for p, state in tower.blocks.items():
        q = point(p)
        state = orient_state(state, turn)
        if state == MAGENTA and "chiseled_bookshelf" in current.get(q, ""):
            continue  # A shelf supports a part just as well.
        if current.setdefault(q, state) != state:
            raise ValueError((q, current[q], state))
    return {
        "index": point(tower.index),
        "maximum": point(tower.maximum),
        "encoding": "Comparator strengths. Index = highest row holding the maximum. Maximum 0 means every score is zero.",
        "index_latency_rt_from_last_output": tower.index_rt,
        "maximum_latency_rt_from_last_output": tower.maximum_rt,
    }


def assemble(
    stages,
    screen_shape=None,
    controls=True,
    gaps=None,
    *,
    bare=False,
    reflect_screen=False,
    argmax=False,
    display=False,
):
    """Join guard, screen, walls and readout along the snake.

    ``reflect_screen`` tells that the placement reflects the machine, so
    everything a player reads has to be built the other way round.
    """
    blocks = {}
    outputs = []
    probes = []
    routes = []
    orders = []

    def merge(src, off=0, sign=1, depth=0):
        for (x, y, z), state in src.items():
            p = (off + sign * x, y, z + depth)
            if p in blocks:
                raise ValueError((p, state, blocks[p]))
            blocks[p] = state if sign == 1 else mirror(state)

    if not stages or not stages[0][0]:
        raise ValueError("At least one nonempty binary affine stage is required")
    argmax = argmax or display
    if argmax:
        if gaps is None:
            raise ValueError("The argmax tower needs analog outputs")
        if len(stages[-1][0]) > ROWS:
            raise ValueError("The argmax tower needs 1 to 16 analog outputs")
    n = len(stages[0][0][0])
    if bare and screen_shape is not None:
        raise ValueError("The editable screen needs the input guard")
    g = None if bare else guard(n)
    if g:
        merge(g.blocks)
    order = list(range(n))
    inputs = []
    screen = None
    if bare:
        inputs = [(i, -2, 1 if i % 2 == 0 else 5) for i in range(n)]
    elif screen_shape:
        screen = build_input_screen(
            *screen_shape, g, bottom=max(18, len(stages[-1][0]) + 2), east_facing=True
        )
        merge(screen.blocks)
        order = list(screen.physical_to_logical)
        if reflect_screen:
            # Reflecting the hardware reverses columns as seen by the player.
            # Reorder the first matrix, screen controls and trace metadata together.
            columns = screen_shape[1]

            def flip(i):
                return i + columns - 1 - 2 * (i % columns)

            order = [flip(i) for i in order]
            pixels = tuple(
                replace(screen.pixels[flip(i)], column=i % columns) for i in range(n)
            )
            screen = replace(screen, pixels=pixels, physical_to_logical=tuple(order))
        inputs = [p.position for p in screen.pixels]
    else:
        for p in g.ports:
            x, y, z = p.data
            inputs.append((x, y, z - 1) if controls else p.input_block)
            if controls:
                blocks[x, y, z] = comparator("north", subtract=False, signal=15)
                blocks[x, y, z - 1] = (
                    "minecraft:waxed_copper_bulb[lit=true,powered=false]"
                )
                blocks[x, y, z - 2] = (
                    "minecraft:stone_button[face=wall,facing=north,powered=false]"
                )
    off = 0
    sign = 1
    for li, (weights, biases) in enumerate(stages):
        depth = li * PITCH
        n = len(order)
        out = len(weights)
        if (
            not weights
            or len(weights) != len(biases)
            or any(len(row) != n for row in weights)
        ):
            raise ValueError(f"Stage {li} has incompatible dimensions")
        if li < len(stages) - 1 and max(biases) > 0:
            raise ValueError(
                "Hidden comparators must be idle low before an observer handoff"
            )
        orders.append(order)
        current = wall(
            [[row[i] for i in order] for row in weights],
            biases,
            levers=bare and li == 0,
        )
        if li == len(stages) - 1 and gaps is not None:
            taps, score_pos = readout(biases, gaps, current)
            if argmax:
                # Each turn of the snake mirrors the next wall, and so may the placement.
                mirrored = (sign == 1) == reflect_screen
                argmax_info = attach_argmax(
                    score_pos, current, display=display, mirrored=mirrored
                )

            def transform(p, off=off, sign=sign, depth=depth):
                x, y, z = p
                return off + sign * x, y, z + depth

            analog_outputs = [transform(p) for p in score_pos]
            analog_taps = [[transform(p) for p in row] for row in taps]
            if argmax:
                for port in ("index", "maximum"):
                    argmax_info[port] = transform(argmax_info[port])
        merge(current, off, sign, depth)
        outputs.append([(off - sign * (1 + y % 2), y, depth + 6) for y in range(out)])
        probes.append([(off + sign * i, -1, depth + 2 + 2 * (i % 2)) for i in range(n)])
        if li + 1 < len(stages):
            handoff, lanes, start = route(out)
            anchor = off - 2 * sign
            merge(handoff, anchor, sign, depth + 6)
            for lane in lanes:
                for key in ("source", "terminal", "probe"):
                    x, y, z = lane[key]
                    lane[key] = (anchor + sign * x, y, depth + 6 + z)
                assert lane["source"] == outputs[-1][lane["row"]]
            routes.append({"start": start, "lanes": lanes})
            order = [lane["row"] for lane in lanes]
            off = anchor + sign * (out - 1)
            sign = -sign
    info = {
        "sizes": [len(stages[0][0][0])] + [len(w) for w, b in stages],
        "inputs": inputs,
        "orders": orders,
        "outputs": outputs,
        "probes": probes,
        "routes": routes,
    }
    if gaps is not None:
        info["analog_outputs"] = analog_outputs
        info["analog_taps"] = analog_taps
    if screen:
        info["input_screen"] = screen.manifest()
    info["pitch"] = PITCH
    info["handoff"] = "aligned_rail"
    info["layout_note"] = (
        "Row zero drives phase zero. Use a complete build when changing layout."
    )
    info["frame_period_gt"] = 5
    if argmax:
        info["argmax"] = argmax_info
    if display:
        info["display"] = {
            "digit": "Index as a hex digit. Blank while the maximum is zero.",
            "bar": "Lit lamps = maximum, 0 to 15.",
            "latency_rt_from_last_output": DISPLAY_RT,
        }
    if g:
        info["input_guard"] = g.manifest()
        info["switch"] = g.run_switch
        info["clock"] = g.clock
        info["guard_phases"] = [p.clock_tap_gt for p in g.ports]
        info["run_switch_powered_means"] = "running"
        info["data_sockets"] = [p.data for p in g.ports]
    info["activation_latency_rt"] = ACTIVATION_RT if gaps is not None else 0
    info["input_launch_phases_rt"] = [phase(len(inputs), i) for i in range(len(inputs))]
    base = 0
    offsets = []
    for j, (matrix, _) in enumerate(stages):
        base += len(matrix[0]) // 2 + 6
        offsets.append(base)
        if j < len(routes):
            base += routes[j]["start"] + 1
    info["bottom_comparator_rt"] = offsets
    info["last_result_rt_from_first_input_torch"] = (
        base + len(stages[-1][0]) - 1 + info["activation_latency_rt"]
    )
    if g and not screen and controls:
        info["buttons"] = [(x, y, z - 1) for x, y, z in inputs]
    return blocks, info


def save(blocks, manifest, output, *, weights_only=False):
    """Write full and shelf-only schematics relative to the same paste anchor."""
    schematic = mcschematic.MCSchematic()
    low = tuple(min(c) for c in zip(*blocks))
    high = tuple(max(c) for c in zip(*blocks))
    for p, state in blocks.items():
        if not weights_only or "chiseled_bookshelf" in state:
            schematic.setBlock(p, state)
    path = write_schematic(schematic, Path(output), paste_origin=(0, 0, 0))
    size = schematic.getStructure()
    score = "analog_outputs" in manifest
    if "input_screen" in manifest:
        encoding = "physical 1 - pixel"
    elif "buttons" in manifest:
        encoding = "unlit input bulb = 1"
    elif "input_guard" in manifest:
        encoding = "powered input block = 0"
    else:
        encoding = "powered lever = 1"
    info = {
        **manifest,
        "format": "mcnn.binary.snake.v1",
        "weights_only": weights_only,
        "paste_origin": (0, 0, 0),
        "paste_offset": size.getBounds()[0],
        "circuit_bounds": {"min": low, "max": high},
        "placed_blocks": len(size.getBlockStates()),
        "physical_to_logical_inputs": manifest["orders"],
        "input_encoding": encoding,
        "bounds": {"min": size.getBounds()[0], "max": size.getBounds()[1]},
        **({"paste_command": "//paste -a"} if weights_only else {}),
        "readout": manifest.get("analog_outputs", manifest["outputs"][-1]),
        "output_protocol": "Analog strength 0–15"
        if score
        else "Comparator powered iff margin > 0",
        "initial_state": (
            "Stop clock and paste without updates. Keep all transport bulbs unlit. The input buttons toggle the initially lit data bulbs on a button build."
            if "input_guard" in manifest
            else "Paste without updates with levers off and transport bulbs unlit. Follow the listed input phases."
        ),
        "timing_reference": "Ticks are RT from the first scheduled input torch transition except fields marked GT. Each ascending row adds one RT.",
    }
    return path, write_manifest(path, info)
