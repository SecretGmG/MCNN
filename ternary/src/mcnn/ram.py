"""Compile streamed MCNN parameters into the event RAM hardware format."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path

import mcschematic
import torch
from torch import Tensor

from .high_signal import MAX_SIGNAL_STRENGTH, barrel_block
from .minecraft_network import (
    ACCUMULATOR_ZERO,
    NEURONS_PER_RAM_SLICE,
    MinecraftNetwork,
    barrel_shifter_schedule,
    physical_order_logical_indices,
)

BARREL_SIGNAL_OFFSET = 15
WEIGHT_BARREL_OFFSET = 2 * BARREL_SIGNAL_OFFSET
ACTIVATION_BARREL_OFFSET = 2 * BARREL_SIGNAL_OFFSET
MIN_WEIGHT_BYTE = 0
MAX_WEIGHT_BYTE = 255
MIN_ACTIVATION_OPERAND = 0
MAX_ACTIVATION_OPERAND = MAX_SIGNAL_STRENGTH - ACTIVATION_BARREL_OFFSET
MIN_EVENT_DURATION_RT = 2
MAX_EVENT_DURATION_RT = 8
EVENT_DURATIONS_RT = (2, 4, 6, 8)
WEIGHT_DURATION_RT = 8
ACTIVATION_VALUE_DURATION_RT = 2
LAYER_HANDOFF_RT = 8
ACTIVATION_END_RESET_RT = LAYER_HANDOFF_RT
FINAL_CLEAR_OPERAND = MAX_SIGNAL_STRENGTH - BARREL_SIGNAL_OFFSET

if ACTIVATION_BARREL_OFFSET + MAX_ACTIVATION_OPERAND > MAX_SIGNAL_STRENGTH:
    raise RuntimeError("encoded RAM range exceeds the available barrel signal range")


class RamOpcode(IntEnum):
    """One-redstone-tick control pulse emitted on an event's rising edge."""

    IDLE = 0b00
    WEIGHT = 0b01
    ACTIVATION_START = 0b10
    ACTIVATION_END = 0b11

    @property
    def bits(self) -> tuple[int, int]:
        return ((int(self) >> 1) & 1, int(self) & 1)


def encode_barrel_signal(value: int, opcode: RamOpcode) -> int:
    """Encode an event operand for the ROM barrel feeding its data path."""
    if opcode is RamOpcode.WEIGHT:
        if not MIN_WEIGHT_BYTE <= value <= MAX_WEIGHT_BYTE:
            raise ValueError(f"packed weight byte {value} is outside [0, 255]")
        return WEIGHT_BARREL_OFFSET + value
    if opcode is RamOpcode.ACTIVATION_END and value == FINAL_CLEAR_OPERAND:
        return MAX_SIGNAL_STRENGTH
    if not MIN_ACTIVATION_OPERAND <= value <= MAX_ACTIVATION_OPERAND:
        raise ValueError(
            f"activation operand {value} is outside "
            f"[{MIN_ACTIVATION_OPERAND}, {MAX_ACTIVATION_OPERAND}]"
        )
    return ACTIVATION_BARREL_OFFSET + value


@dataclass(frozen=True)
class RamSegment:
    """Activation operand or packed weight held for a time interval."""

    duration_rt: int
    value: int | None
    opcode: RamOpcode = RamOpcode.IDLE
    layer_index: int | None = None
    role: str = ""

    def __post_init__(self) -> None:
        if self.duration_rt < MIN_EVENT_DURATION_RT or self.duration_rt % 2:
            raise ValueError("RAM segment durations must be positive multiples of 2 RT")
        if (
            self.value is not None
            and not (
                MIN_ACTIVATION_OPERAND <= self.value <= MAX_ACTIVATION_OPERAND
                or (
                    self.opcode is RamOpcode.ACTIVATION_END
                    and self.value == FINAL_CLEAR_OPERAND
                )
            )
        ):
            raise ValueError(
                f"RAM operand {self.value} is outside "
                f"[{MIN_ACTIVATION_OPERAND}, {MAX_ACTIVATION_OPERAND}], "
                f"or the final-clear operand {FINAL_CLEAR_OPERAND}"
            )


@dataclass(frozen=True)
class RamEvent:
    """One physical RAM module after timing and value compression."""

    start_rt: int
    duration_rt: int
    opcode: RamOpcode
    value: int
    write_value: bool
    layer_index: int | None
    role: str

    @property
    def opcode_bits(self) -> tuple[int, int]:
        return self.opcode.bits

    @property
    def barrel_signal(self) -> int:
        return encode_barrel_signal(self.value, self.opcode)

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["opcode"] = self.opcode.name.lower()
        result["opcode_bits"] = list(self.opcode_bits)
        result["barrel_signal"] = self.barrel_signal
        return result


@dataclass(frozen=True)
class RamProgram:
    """A complete event stream for one four-neuron hardware slice."""

    events: tuple[RamEvent, ...]

    @property
    def duration_rt(self) -> int:
        if not self.events:
            return 0
        last = self.events[-1]
        return last.start_rt + last.duration_rt

    @property
    def barrel_count(self) -> int:
        return sum(event.write_value for event in self.events)

    def to_dict(self) -> dict[str, object]:
        return {
            "duration_rt": self.duration_rt,
            "event_count": len(self.events),
            "barrel_count": self.barrel_count,
            "saved_barrels": len(self.events) - self.barrel_count,
            "activation_operand_range": [
                MIN_ACTIVATION_OPERAND,
                MAX_ACTIVATION_OPERAND,
            ],
            "barrel_encoding": {
                "weight": "30 + packed byte",
                "activation": "30 + activation operand",
                "final_clear": "maximum signal 1387",
            },
            "events": [event.to_dict() for event in self.events],
        }


@dataclass(frozen=True)
class StackedRamEvent:
    """One shared timing column with one value for each vertical RAM slice."""

    start_rt: int
    duration_rt: int
    opcode: RamOpcode
    values: tuple[int, ...]
    layer_index: int | None
    role: str

    @property
    def opcode_bits(self) -> tuple[int, int]:
        return self.opcode.bits

    @property
    def barrel_signals(self) -> tuple[int, ...]:
        return tuple(encode_barrel_signal(value, self.opcode) for value in self.values)

    def to_dict(self) -> dict[str, object]:
        return {
            "start_rt": self.start_rt,
            "duration_rt": self.duration_rt,
            "opcode": self.opcode.name.lower(),
            "opcode_bits": list(self.opcode_bits),
            "values": list(self.values),
            "barrel_signals": list(self.barrel_signals),
            "layer_index": self.layer_index,
            "role": self.role,
        }


@dataclass(frozen=True)
class StackedRamProgram:
    """A shared control lane and vertically stacked four-neuron value slices."""

    events: tuple[StackedRamEvent, ...]
    lane_count: int

    @property
    def duration_rt(self) -> int:
        if not self.events:
            return 0
        last = self.events[-1]
        return last.start_rt + last.duration_rt

    @property
    def barrel_count(self) -> int:
        return len(self.events) * self.lane_count

    def to_dict(self) -> dict[str, object]:
        return {
            "duration_rt": self.duration_rt,
            "event_count": len(self.events),
            "lane_count": self.lane_count,
            "barrel_count": self.barrel_count,
            "activation_operand_range": [
                MIN_ACTIVATION_OPERAND,
                MAX_ACTIVATION_OPERAND,
            ],
            "barrel_encoding": {
                "weight": "30 + packed byte",
                "activation": "30 + activation operand",
                "final_clear": "maximum signal 1387",
            },
            "events": [event.to_dict() for event in self.events],
        }


def pack_weight_pairs(pairs: Sequence[tuple[int, int]]) -> int:
    """Pack four ``(add, subtract)`` decoder pairs as ``NNNNPPPP``."""
    if len(pairs) != NEURONS_PER_RAM_SLICE:
        raise ValueError("one weight byte requires exactly four bit pairs")
    positive = 0
    negative = 0
    for add, subtract in pairs:
        if add not in (0, 1) or subtract not in (0, 1):
            raise ValueError("weight decoder bits must be zero or one")
        positive = (positive << 1) | add
        negative = (negative << 1) | subtract
    return (negative << 4) | positive


def pack_weight_byte(weights: Sequence[int]) -> int:
    """Pack four ternary weights as ``NNNNPPPP``."""
    for weight in weights:
        if weight not in (-1, 0, 1):
            raise ValueError(f"weight {weight} is not ternary")
    return pack_weight_pairs(
        [(int(weight > 0), int(weight < 0)) for weight in weights]
    )


def threshold_subtractions(cumulative_thresholds: Sequence[int]) -> list[int]:
    """Convert cumulative threshold locations to hardware subtraction values."""
    thresholds = [int(value) for value in cumulative_thresholds]
    if thresholds != sorted(thresholds):
        raise ValueError("activation thresholds must be nondecreasing")
    if thresholds and thresholds[0] < 0:
        raise ValueError("activation thresholds must be nonnegative")
    previous = 0
    result = []
    for threshold in thresholds:
        result.append(threshold - previous)
        previous = threshold
    return result


def physical_weight_stream(
    weights: Tensor,
    cycle_count: int | None = None,
    *,
    phase_cycles: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Map logical weights onto physical lanes, cycles, and bubble positions."""
    if weights.ndim != 2:
        raise ValueError("weights must have shape [output_size, input_size]")
    output_size, input_size = weights.shape
    schedule = barrel_shifter_schedule(
        input_size,
        output_size,
        cycle_count,
        phase_cycles=phase_cycles,
    )
    valid = schedule >= 0
    output_indices = torch.arange(output_size, device=weights.device)[:, None]
    stream = weights[output_indices, schedule.clamp_min(0).to(weights.device)]
    return torch.where(valid.to(weights.device), stream, 0), schedule


def compile_segments(segments: Iterable[RamSegment]) -> RamProgram:
    """Compress a logical stream into legal physical RAM modules.

    Equal physical signals retain the existing barrel output. Adjacent
    opcode-free holds are coalesced when their combined duration fits in one
    module. Longer holds are split into 8 RT timing-only modules without
    duplicating the barrel.
    """
    normalized: list[RamSegment] = []
    for segment in segments:
        remaining = segment.duration_rt
        first = True
        while remaining:
            duration = min(MAX_EVENT_DURATION_RT, remaining)
            if remaining - duration == 1:
                duration -= 1
            opcode = segment.opcode if first else RamOpcode.IDLE
            part = RamSegment(
                duration_rt=duration,
                value=segment.value,
                opcode=opcode,
                layer_index=segment.layer_index,
                role=segment.role if first else f"{segment.role}_continued",
            )
            if (
                normalized
                and part.opcode is RamOpcode.IDLE
                and normalized[-1].value == part.value
                and (
                    part.value is None
                    or encode_barrel_signal(
                        int(normalized[-1].value), normalized[-1].opcode
                    )
                    == encode_barrel_signal(int(part.value), part.opcode)
                )
                and normalized[-1].layer_index == part.layer_index
                and normalized[-1].duration_rt + part.duration_rt <= MAX_EVENT_DURATION_RT
            ):
                previous = normalized[-1]
                normalized[-1] = RamSegment(
                    duration_rt=previous.duration_rt + part.duration_rt,
                    value=previous.value,
                    opcode=previous.opcode,
                    layer_index=previous.layer_index,
                    role=previous.role,
                )
            else:
                normalized.append(part)
            remaining -= duration
            first = False

    events: list[RamEvent] = []
    current_value: int | None = None
    current_barrel_signal: int | None = None
    start_rt = 0
    for segment in normalized:
        value = current_value if segment.value is None else segment.value
        if value is None:
            raise ValueError("the first RAM segment must provide a value")
        barrel_signal = (
            current_barrel_signal
            if segment.value is None
            else encode_barrel_signal(value, segment.opcode)
        )
        if barrel_signal is None:
            raise RuntimeError("RAM barrel signal was not initialized")
        event = RamEvent(
            start_rt=start_rt,
            duration_rt=segment.duration_rt,
            opcode=segment.opcode,
            value=value,
            write_value=current_barrel_signal != barrel_signal,
            layer_index=segment.layer_index,
            role=segment.role,
        )
        events.append(event)
        current_value = value
        current_barrel_signal = barrel_signal
        start_rt += segment.duration_rt
    return RamProgram(tuple(events))


def compile_stacked_segments(
    lane_segments: Sequence[Sequence[RamSegment]],
) -> StackedRamProgram:
    """Compress aligned lanes using complete vertical value columns.

    A timing column can be coalesced with its predecessor only when every
    stacked lane retains the same value. Opcodes remain shared and explicit.
    """
    if not lane_segments:
        raise ValueError("at least one RAM lane is required")
    segment_count = len(lane_segments[0])
    if not segment_count:
        raise ValueError("RAM lanes cannot be empty")
    if any(len(segments) != segment_count for segments in lane_segments):
        raise ValueError("stacked RAM lanes must have aligned segment counts")

    lane_count = len(lane_segments)
    current_values: list[int | None] = [None] * lane_count
    normalized: list[
        tuple[int, tuple[int, ...], RamOpcode, int | None, str]
    ] = []

    for segment_index in range(segment_count):
        column = [segments[segment_index] for segments in lane_segments]
        reference = column[0]
        if any(
            segment.duration_rt != reference.duration_rt
            or segment.opcode is not reference.opcode
            or segment.layer_index != reference.layer_index
            for segment in column[1:]
        ):
            raise ValueError(
                f"stacked RAM schedules diverge at segment {segment_index}"
            )

        for lane, segment in enumerate(column):
            if segment.value is not None:
                current_values[lane] = segment.value
        if any(value is None for value in current_values):
            raise ValueError("the first stacked RAM column must provide every value")
        values = tuple(int(value) for value in current_values if value is not None)

        remaining = reference.duration_rt
        first = True
        while remaining:
            duration = min(MAX_EVENT_DURATION_RT, remaining)
            if remaining - duration == 1:
                duration -= 1
            opcode = reference.opcode if first else RamOpcode.IDLE
            role = reference.role if first else f"{reference.role}_continued"
            if (
                normalized
                and opcode is RamOpcode.IDLE
                and normalized[-1][1] == values
                and tuple(
                    encode_barrel_signal(value, normalized[-1][2])
                    for value in normalized[-1][1]
                )
                == tuple(encode_barrel_signal(value, opcode) for value in values)
                and normalized[-1][3] == reference.layer_index
                and normalized[-1][0] + duration <= MAX_EVENT_DURATION_RT
            ):
                previous = normalized[-1]
                normalized[-1] = (
                    previous[0] + duration,
                    previous[1],
                    previous[2],
                    previous[3],
                    previous[4],
                )
            else:
                normalized.append(
                    (duration, values, opcode, reference.layer_index, role)
                )
            remaining -= duration
            first = False

    events: list[StackedRamEvent] = []
    start_rt = 0
    for duration, values, opcode, layer_index, role in normalized:
        events.append(
            StackedRamEvent(
                start_rt=start_rt,
                duration_rt=duration,
                opcode=opcode,
                values=values,
                layer_index=layer_index,
                role=role,
            )
        )
        start_rt += duration
    return StackedRamProgram(tuple(events), lane_count)


def layer_segments(
    weights: Tensor,
    cumulative_thresholds: Tensor | Sequence[int] | Sequence[Sequence[int]],
    *,
    layer_index: int = 0,
    biases: Tensor | Sequence[int] | None = None,
    weight_labels: Sequence[str] | None = None,
) -> list[RamSegment]:
    """Compile one ``[4, inputs]`` block into generic logical RAM segments."""
    discrete = weights.detach().cpu().round().to(torch.int16)
    if discrete.ndim != 2 or discrete.shape[0] != NEURONS_PER_RAM_SLICE:
        raise ValueError("weights must have shape [4, input_size]")
    if bool(((discrete < -1) | (discrete > 1)).any()):
        raise ValueError("weights must be ternary")
    if weight_labels is not None and len(weight_labels) != discrete.shape[1]:
        raise ValueError("weight_labels must identify every serialized weight byte")

    segments = [
        RamSegment(
            duration_rt=WEIGHT_DURATION_RT,
            value=pack_weight_byte(discrete[:, input_index].tolist()),
            opcode=RamOpcode.WEIGHT,
            layer_index=layer_index,
            role=(
                weight_labels[input_index]
                if weight_labels is not None
                else f"weight_{input_index}"
            ),
        )
        for input_index in range(discrete.shape[1])
    ]
    if isinstance(cumulative_thresholds, Tensor):
        threshold_matrix = cumulative_thresholds.detach().cpu().round().to(torch.int64)
    else:
        threshold_matrix = torch.as_tensor(cumulative_thresholds).round().to(torch.int64)
    if threshold_matrix.ndim == 1:
        threshold_matrix = threshold_matrix.expand(NEURONS_PER_RAM_SLICE, -1)
    if (
        threshold_matrix.ndim != 2
        or threshold_matrix.shape[0] != NEURONS_PER_RAM_SLICE
    ):
        raise ValueError("thresholds must have shape [steps] or [4, steps]")
    if bool((threshold_matrix[:, 1:] < threshold_matrix[:, :-1]).any()):
        raise ValueError("activation thresholds must be nondecreasing per neuron")

    if biases is None:
        bias_values = torch.zeros(NEURONS_PER_RAM_SLICE, dtype=torch.int64)
    elif isinstance(biases, Tensor):
        bias_values = biases.detach().cpu().round().to(torch.int64).flatten()
    else:
        bias_values = torch.as_tensor(biases).round().to(torch.int64).flatten()
    if bias_values.shape != (NEURONS_PER_RAM_SLICE,):
        raise ValueError("biases must contain exactly four values")

    for neuron_index, value in enumerate(bias_values.tolist()):
        segments.append(
            RamSegment(
                duration_rt=ACTIVATION_VALUE_DURATION_RT,
                value=ACCUMULATOR_ZERO + value,
                opcode=(
                    RamOpcode.ACTIVATION_START
                    if neuron_index == 0
                    else RamOpcode.IDLE
                ),
                layer_index=layer_index,
                role=f"activation_threshold_0_{neuron_index}",
            )
        )

    subtractions = torch.empty_like(threshold_matrix)
    if threshold_matrix.shape[1]:
        subtractions[:, 0] = threshold_matrix[:, 0]
        subtractions[:, 1:] = threshold_matrix[:, 1:] - threshold_matrix[:, :-1]
    for threshold_index in range(threshold_matrix.shape[1]):
        for neuron_index, value in enumerate(subtractions[:, threshold_index].tolist()):
            segments.append(
                RamSegment(
                    duration_rt=ACTIVATION_VALUE_DURATION_RT,
                    value=value,
                    opcode=RamOpcode.IDLE,
                    layer_index=layer_index,
                    role=(
                        f"activation_threshold_{threshold_index + 1}_{neuron_index}"
                    ),
                )
            )
    segments.append(
        RamSegment(
            duration_rt=LAYER_HANDOFF_RT,
            value=FINAL_CLEAR_OPERAND,
            opcode=RamOpcode.ACTIVATION_END,
            layer_index=layer_index,
            role="activation_end_zero_and_handoff",
        )
    )
    return segments


def _network_lane_segments(network: MinecraftNetwork) -> tuple[tuple[RamSegment, ...], ...]:
    """Build synchronized logical streams for every four-neuron lane."""
    lane_count = network.layers[0].output_size // NEURONS_PER_RAM_SLICE
    lane_segments: list[list[RamSegment]] = [[] for _ in range(lane_count)]

    for layer_index, layer in enumerate(network.layers):
        weight = layer.discrete_weight().detach().cpu().to(torch.int16)
        biases = layer.encoded_bias(rounded=True).detach().cpu().to(torch.int16)
        post_bias_thresholds = (
            layer.ordered_post_bias_thresholds(rounded=True)
            .detach()
            .cpu()
            .to(torch.int16)
        )
        streamed_weight, _ = physical_weight_stream(
            weight,
            layer.weight_cycles,
            phase_cycles=layer.shifter_phase_cycles,
        )
        physical_order = physical_order_logical_indices(layer.output_size)
        for lane_index in range(lane_count):
            start = lane_index * NEURONS_PER_RAM_SLICE
            stop = start + NEURONS_PER_RAM_SLICE
            output_indices = physical_order[start:stop]
            lane_weight = streamed_weight[output_indices]
            lane_biases = biases[output_indices]
            cumulative = post_bias_thresholds[output_indices]
            lane_segments[lane_index].extend(
                layer_segments(
                    lane_weight,
                    cumulative,
                    layer_index=layer_index,
                    biases=lane_biases,
                    weight_labels=[
                        f"weight_cycle_{index}"
                        for index in range(streamed_weight.shape[1])
                    ],
                )
            )
    return tuple(tuple(segments) for segments in lane_segments)


def compile_network_ram(network: MinecraftNetwork) -> tuple[RamProgram, ...]:
    """Compile independent RAM programs, primarily for lane-level debugging."""
    return tuple(
        compile_segments(segments) for segments in _network_lane_segments(network)
    )


def compile_network_stacked_ram(network: MinecraftNetwork) -> StackedRamProgram:
    """Compile one shared control lane with vertically stacked value slices.

    Every logical neuron may use independent thresholds. Equal values are
    compressed automatically, so sharing thresholds within a four-neuron lane
    remains a useful ROM-size convention. Missing lanes in narrower layers
    receive zeros so the complete stack follows one synchronized schedule.
    """
    return compile_stacked_segments(_network_lane_segments(network))


BLUE = "minecraft:blue_concrete"
WEIGHT_MATERIAL = "minecraft:lime_terracotta"
BIAS_MATERIAL = "minecraft:green_terracotta"
THRESHOLD_MATERIAL = "minecraft:brown_terracotta"
RESET_MATERIAL = "minecraft:red_terracotta"
AIR = "minecraft:air"


def _repeater(facing: str, delay: int) -> str:
    return (
        f"minecraft:repeater[delay={delay},facing={facing},"
        "locked=false,powered=false]"
    )


def _observer(facing: str) -> str:
    return f"minecraft:observer[facing={facing},powered=false]"


def _comparator(facing: str, mode: str = "compare", *, powered: bool = False) -> str:
    state = str(powered).lower()
    return f"minecraft:comparator[facing={facing},mode={mode},powered={state}]"


def _wall_torch(facing: str, *, lit: bool) -> str:
    state = str(lit).lower()
    return f"minecraft:redstone_wall_torch[facing={facing},lit={state}]"


def _delay_pair(duration_rt: int) -> tuple[int | None, int]:
    """Encode a hold after the boundary observer's fixed one-RT launch delay."""
    if duration_rt not in EVENT_DURATIONS_RT:
        raise ValueError("physical event duration must be one of 2, 4, 6, or 8 RT")
    programmable_delay = duration_rt - 1
    if programmable_delay == 1:
        return None, 1
    first = min(4, programmable_delay - 1)
    return first, programmable_delay - first


def _place_runtime_module(
    schematic: mcschematic.MCSchematic,
    center_x: int,
    z_offset: int,
    opcode: RamOpcode,
) -> None:
    def put(x: int, y: int, z: int, block: str) -> None:
        schematic.setBlock((x, y, z + z_offset), block)

    # Opcode launch hardware belongs to the leading half of each event module.
    for z in (2, 3):
        put(center_x, 0, z, BLUE)
        put(center_x + 1, 1, z, BLUE)
        put(center_x, 1, z, _repeater("east", 1))

    for bit, z in zip(opcode.bits, (2, 3), strict=True):
        if bit:
            put(center_x + 1, 2, z, _observer("up"))

    put(center_x, 3, 1, _observer("east"))
    put(center_x + 1, 3, 1, _observer("up"))
    put(center_x, 3, 2, _observer("north"))
    put(center_x, 3, 3, "minecraft:waxed_copper_bulb[lit=true,powered=false]")
    put(center_x + 1, 3, 2, _observer("up"))
    put(center_x + 1, 3, 3, "minecraft:waxed_copper_bulb[lit=true,powered=false]")
    put(center_x, 4, 3, _observer("down"))
    put(center_x + 1, 4, 2, _observer("up"))
    put(center_x + 1, 4, 3, _observer("up"))
    put(center_x, 5, 1, _observer("west"))
    # Observe the inter-column timing repeater and launch this ROM column upward.
    put(center_x + 1, 5, 1, _observer("down"))
    put(center_x, 5, 2, _observer("north"))
    put(center_x, 5, 3, BLUE)
    put(center_x + 1, 5, 2, _observer("west"))
    put(center_x + 1, 5, 3, _observer("north"))
    put(center_x, 6, 1, BLUE)
    put(center_x, 6, 2, _comparator("south", powered=True))
    put(center_x, 6, 3, "minecraft:waxed_copper_bulb[lit=true,powered=false]")
    put(center_x, 7, 1, "minecraft:redstone_torch[lit=false]")


def _place_value_cell(
    schematic: mcschematic.MCSchematic,
    center_x: int,
    z_offset: int,
    signal: int,
    *,
    material: str,
    y_offset: int = 0,
) -> None:
    """Place the source schematic's compact high-signal value-change cell."""
    def put(x: int, y: int, z: int, block: str) -> None:
        schematic.setBlock((x, y + y_offset, z + z_offset), block)

    value_x = center_x + 1
    put(value_x, 9, 0, barrel_block(signal))
    put(center_x, 8, 1, material)
    put(value_x, 8, 1, _wall_torch("east", lit=True))
    put(value_x, 8, 2, material)
    put(center_x, 8, 3, material)
    put(center_x, 9, 1, _wall_torch("west", lit=False))
    put(value_x, 9, 1, material)
    put(center_x, 9, 2, "minecraft:redstone_block")
    put(value_x, 9, 2, _comparator("north", "subtract"))
    output_position = (center_x - 1, 9 + y_offset, 3 + z_offset)
    if schematic.getBlockStateAt(output_position) == AIR:
        put(center_x - 1, 9, 3, material)
    put(center_x, 9, 3, _comparator("east"))
    put(value_x, 9, 3, material)


def _value_cell_material(event: RamEvent | StackedRamEvent) -> str:
    """Color one value cell by its role in the serialized layer."""
    if event.opcode is RamOpcode.WEIGHT or event.role.startswith("weight_"):
        return WEIGHT_MATERIAL
    if event.opcode is RamOpcode.ACTIVATION_END or event.role.startswith(
        "activation_end"
    ):
        return RESET_MATERIAL
    if event.opcode is RamOpcode.ACTIVATION_START or event.role.startswith(
        "activation_threshold_0_"
    ):
        return BIAS_MATERIAL
    return THRESHOLD_MATERIAL


def _place_control_lane(
    schematic: mcschematic.MCSchematic,
    events: Sequence[RamEvent] | Sequence[StackedRamEvent],
    *,
    z_offset: int,
) -> list[int]:
    """Place one shared right-to-left timing and opcode lane."""
    if not events:
        raise ValueError("cannot build an empty RAM program")
    event_count = len(events)
    centers = [3 + 2 * index for index in range(event_count)]

    def put(x: int, y: int, z: int, block: str) -> None:
        schematic.setBlock((x, y, z + z_offset), block)

    for center, event in zip(centers, events, strict=True):
        _place_runtime_module(schematic, center, z_offset, event.opcode)

    # Trigger/termination copied from the audited RAM prototype.
    put(0, 4, 1, "minecraft:waxed_copper_bulb[lit=false,powered=false]")
    put(0, 5, 1, "minecraft:stone_button[face=floor,facing=south,powered=false]")
    put(1, 3, 1, BLUE)
    put(1, 4, 1, _comparator("west"))
    put(2, 3, 1, _observer("up"))
    put(2, 5, 1, _observer("down"))

    # The receiving build supplies this interface repeater. It is retained in
    # the complete prototype and removed only from paste-ready ROM schematics.
    put(2, 4, 1, _repeater("west", 3))

    # Each module owns the timing blocks at center and center + 1. Assigning the
    # second delay to the preceding module corrupts transitions between unlike
    # durations even though runs of equal-duration modules still look correct.
    for center, event in zip(centers, events, strict=True):
        first, second = _delay_pair(event.duration_rt)
        put(center, 4, 1, BLUE if first is None else _repeater("west", first))
        put(center + 1, 4, 1, _repeater("west", second))
    return centers


def build_ram_schematic(
    program: RamProgram,
    *,
    z_offset: int = 0,
    schematic: mcschematic.MCSchematic | None = None,
) -> mcschematic.MCSchematic:
    """Build one right-to-left event RAM from a compiled program."""
    result = schematic or mcschematic.MCSchematic()
    centers = _place_control_lane(result, program.events, z_offset=z_offset)
    for center, event in zip(centers, program.events, strict=True):
        if event.write_value:
            _place_value_cell(
                result,
                center,
                z_offset,
                event.barrel_signal,
                material=_value_cell_material(event),
            )
    return result


def build_stacked_ram_schematic(
    program: StackedRamProgram,
    *,
    z_offset: int = 0,
) -> mcschematic.MCSchematic:
    """Build vertically stacked value slices above one shared control lane."""
    result = mcschematic.MCSchematic()
    centers = _place_control_lane(result, program.events, z_offset=z_offset)
    for center, event in zip(centers, program.events, strict=True):
        for lane, signal in enumerate(event.barrel_signals):
            _place_value_cell(
                result,
                center,
                z_offset,
                signal,
                material=_value_cell_material(event),
                y_offset=2 * (program.lane_count - 1 - lane),
            )
    return result


def build_ram_bank(
    programs: Sequence[RamProgram], *, lane_spacing: int = 6
) -> mcschematic.MCSchematic:
    """Place independent four-neuron RAM lanes side by side."""
    if lane_spacing < 5:
        raise ValueError("lane_spacing must be at least five blocks")
    schematic = mcschematic.MCSchematic()
    for lane, program in enumerate(programs):
        build_ram_schematic(
            program,
            z_offset=lane * lane_spacing,
            schematic=schematic,
        )
    return schematic


def save_ram_schematic(
    programs: Sequence[RamProgram],
    output: str | Path,
    *,
    version: mcschematic.Version = mcschematic.Version.JE_1_21_5,
) -> Path:
    output = Path(output).with_suffix(".schem")
    output.parent.mkdir(parents=True, exist_ok=True)
    schematic = build_ram_bank(programs)
    schematic.save(str(output.parent), output.stem, version)
    return output


def save_stacked_ram_schematic(
    program: StackedRamProgram,
    output: str | Path,
    *,
    version: mcschematic.Version = mcschematic.Version.JE_1_21_5,
) -> Path:
    output = Path(output).with_suffix(".schem")
    output.parent.mkdir(parents=True, exist_ok=True)
    schematic = build_stacked_ram_schematic(program)
    schematic.save(str(output.parent), output.stem, version)
    return output
