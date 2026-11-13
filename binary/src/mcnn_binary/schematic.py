"""Place the binary comparator circuit from a validated signal plan."""

from __future__ import annotations

import json
from pathlib import Path

import mcschematic

from .constants import ConstantSource, constant_encoding
from .export_plan import ExportPlan, compile_export_plan
from .network import BinaryNetwork
from .signals import MAX_SIGNAL, STACK_LIMIT

Position = tuple[int, int, int]
WEIGHT = "minecraft:light_gray_concrete"
INPUT = "minecraft:red_concrete"
INVERT = "minecraft:light_blue_concrete"
ROUTE = "minecraft:blue_concrete"
OUTPUT = "minecraft:green_concrete"
CONNECT = "minecraft:purple_concrete"
TORCH = "minecraft:redstone_torch[lit=true]"
WIRE = "minecraft:redstone_wire"
SLAB = "minecraft:smooth_stone_slab[type=top]"


def comparator(facing: str) -> str:
    return f"minecraft:comparator[facing={facing},mode=subtract,powered=false]"


def wall_torch(facing: str) -> str:
    return f"minecraft:redstone_wall_torch[facing={facing},lit=true]"


def repeater(facing: str, delay: int = 1) -> str:
    if not 1 <= delay <= 4:
        raise ValueError("repeater delay must be in [1, 4]")
    return (
        f"minecraft:repeater[delay={delay},facing={facing},locked=false,powered=false]"
    )


class CircuitBuilder:
    """Small relative-coordinate templates keep circuit geometry explicit."""

    def __init__(self, constant_source: ConstantSource = "barrel") -> None:
        self.constant_block = constant_encoding(constant_source).block
        self.schematic = mcschematic.MCSchematic()

    def place(self, origin: Position, blocks: tuple[tuple[Position, str], ...]) -> None:
        for offset, block in blocks:
            position = tuple(a + b for a, b in zip(origin, offset, strict=True))
            self.schematic.setBlock(position, block)

    def weight_module(self, origin: Position, signal: int | None) -> None:
        self.place(
            origin,
            (
                ((0, 0, 0), WEIGHT),
                ((0, 1, 0), comparator("west")),
                ((1, 1, 0), WEIGHT),
                ((0, 0, 1), WEIGHT),
                ((1, 1, 1), WEIGHT),
                ((0, 1, 2), INVERT),
                ((1, 1, 2), wall_torch("east")),
            ),
        )
        if signal is not None:
            self.place(
                origin,
                (
                    ((0, 1, 1), comparator("south")),
                    ((0, 1, 3), self.constant_block(signal)),
                ),
            )

    def activation_module(self, origin: Position, signal: int) -> None:
        """Ungated subtraction stage: the constant is at z+2 rather than z+3."""
        material = "minecraft:yellow_concrete"
        self.place(
            origin,
            (
                ((0, 0, 0), material),
                ((0, 1, 0), comparator("west")),
                ((1, 1, 0), material),
                ((0, 0, 1), material),
                ((0, 1, 1), comparator("south")),
                ((0, 1, 2), self.constant_block(signal)),
            ),
        )

    def input_source(self, source: int) -> None:
        self.place(
            (2 * source, 0, 0),
            (
                ((0, -3, 2), INPUT),
                ((0, -2, 2), TORCH),
                ((0, -1, 2), INPUT),
                ((0, 0, 2), TORCH),
            ),
        )

    def route_hidden_output(self, x: int, row: int) -> int:
        """Descend to the handoff bus, restoring power every 15 steps."""
        self.place(
            (x, row, 0), (((-1, 0, -1), ROUTE), ((-1, 1, -1), repeater("south")))
        )
        if row % 2:
            self.place((x, row, 0), (((-1, 1, -2), ROUTE),))
        z = -2 - row % 2
        inverted, delay = False, 0
        for step in range(row + 2):
            y = row - step
            if step % 15 == 14:
                self.place(
                    (x + step, y, z),
                    (((-1, 1, 0), wall_torch("east")), ((0, 1, 0), ROUTE)),
                )
                inverted = not inverted
                z = -2 - (row + inverted) % 2
                delay += 1
            self.place((x + step, y, z), (((-1, 0, 0), ROUTE), ((-1, 1, 0), WIRE)))
        terminal = wall_torch("north") if inverted else repeater("south")
        if not inverted:
            self.place((x + row, -2, z - 1), (((0, 0, 0), ROUTE),))
        self.place((x + row, -1, z - 1), (((0, 0, 0), terminal),))
        if z == -2:
            self.place((x + row, -2, -4), (((0, 0, 0), ROUTE), ((0, 1, 0), WIRE)))
        self.place(
            (x + row, -2, -5), (((0, 0, 0), SLAB), ((0, 1, 0), repeater("south")))
        )
        return delay

    def connector(self, x: int, delay: int) -> None:
        self.place(
            (x, 0, 0),
            (
                ((0, -3, 2), CONNECT),
                ((0, -2, 2), TORCH),
                ((0, -1, 2), CONNECT),
                ((0, 0, 2), TORCH),
            ),
        )
        for z in range(-5, 2):
            ticks = min(2, delay)
            self.place(
                (x, -4, z),
                (
                    ((0, 0, 0), CONNECT),
                    ((0, 1, 0), repeater("north", ticks) if ticks else WIRE),
                ),
            )
            delay -= ticks
        z = -6
        # Finish every extra delay cell, then close the route. The old exporter
        # returned inside this loop, leaving long-delay connectors unfinished.
        while delay:
            ticks = min(2, delay)
            self.place(
                (x, -4, z),
                (
                    ((0, 0, 0), CONNECT),
                    ((0, 2, 0), CONNECT),
                    ((0, 1, 0), repeater("north", ticks)),
                ),
            )
            delay -= ticks
            z -= 1
        self.place(
            (x, -3, z),
            (
                ((0, 0, 0), CONNECT),
                ((0, 1, 0), WIRE),
                ((0, 2, 0), CONNECT),
            ),
        )

    def output(self, position: Position, output: int, binary: bool) -> None:
        # Java 1.21.5 text components are NBT strings, not JSON encoded strings.
        sign = (
            "minecraft:oak_wall_sign[facing=north,waterlogged=false]{"
            'front_text:{color:"black",has_glowing_text:0b,'
            f'messages:["{output}","","",""]}},'
            'back_text:{color:"black",has_glowing_text:0b,messages:["","","",""]},'
            "is_waxed:0b}"
        )
        self.place(
            position,
            (
                ((0, -1, 0), OUTPUT),
                ((0, 0, 0), repeater("north") if binary else WIRE),
                ((0, 1, 0), OUTPUT),
                ((0, -1, -1), sign),
            ),
        )


def build_schematic(
    network: BinaryNetwork | ExportPlan,
    *,
    constant_source: ConstantSource | None = None,
) -> mcschematic.MCSchematic:
    plan = (
        compile_export_plan(network, constant_source=constant_source or "barrel")
        if isinstance(network, BinaryNetwork)
        else network
    )
    if constant_source is not None and constant_source != plan.constant_source:
        raise ValueError("constant_source does not match the compiled plan")
    builder = CircuitBuilder(plan.constant_source)
    for source in range(plan.layers[0].input_size):
        builder.input_source(source)
    for index, layer in enumerate(plan.layers):
        last = index == len(plan.layers) - 1
        delays = []
        for output, neuron in enumerate(layer.neurons):
            for source, signal in enumerate(neuron.weight_signals):
                builder.weight_module(layer.module_origin(output, source), signal)
            builder.schematic.setBlock(
                layer.bias_position(output), builder.constant_block(neuron.bias_signal)
            )
            if last:
                builder.output(
                    layer.output_position(output),
                    output,
                    layer.activation == "binary_step",
                )
            else:
                delays.append(
                    builder.route_hidden_output(
                        layer.x + output + 2 * layer.input_size, output
                    )
                )
        if delays:
            maximum_delay = max(delays)
            for output, delay in enumerate(delays):
                builder.connector(
                    layer.x + 2 * layer.input_size + 2 * output, maximum_delay - delay
                )
    return builder.schematic


def save_schematic(
    network: BinaryNetwork,
    path: str | Path,
    *,
    version: mcschematic.Version = mcschematic.Version.JE_1_21_5,
    constant_source: ConstantSource = "barrel",
) -> Path:
    path = Path(path).with_suffix(".schem")
    schematic = build_schematic(network, constant_source=constant_source)
    path.parent.mkdir(parents=True, exist_ok=True)
    schematic.save(str(path.parent), path.stem, version)
    return path


def export_network(
    network: BinaryNetwork,
    path: str | Path,
    *,
    constant_source: ConstantSource = "barrel",
) -> tuple[Path, Path]:
    """Save a schematic plus its calibrated signals and interface coordinates."""
    plan = compile_export_plan(network, constant_source=constant_source)
    schematic = build_schematic(plan)
    path = Path(path).with_suffix(".schem")
    manifest = plan.to_dict()
    minimum, maximum = schematic.getStructure().getBounds()
    manifest.update(
        {
            "minecraft_version": "Java 1.21.5",
            "bounds": {"min": minimum, "max": maximum},
            "paste_origin": [0, 0, 0],
            "input_control_blocks": [
                (2 * source, -3, 2) for source in range(plan.layers[0].input_size)
            ],
            "outputs": [
                plan.layers[-1].output_position(i)
                for i in range(len(plan.layers[-1].neurons))
            ],
            "output_encoding": "0/15 represents 0/1"
            if plan.layers[-1].activation == "binary_step"
            else "signal strength 0..15",
            "hardware_validation": "Structure and signal encoding checked; not simulated in Minecraft.",
        }
    )
    if constant_source == "barrel":
        manifest.update(barrel_stack_limit=STACK_LIMIT, barrel_max_signal=MAX_SIGNAL)
    else:
        manifest["bookshelf_encoding"] = (
            "last_interacted_slot = signal - 1; -1 represents zero"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    schematic.save(str(path.parent), path.stem, mcschematic.Version.JE_1_21_5)
    manifest_path = path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path, manifest_path
