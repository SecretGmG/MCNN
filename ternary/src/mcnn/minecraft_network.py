"""Exact and trainable models for the streamed Minecraft neural network."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn

NEURONS_PER_RAM_SLICE = 4
ACTIVATION_STEPS = 15
MAX_ENCODED_VALUE = 512
ACCUMULATOR_LIMIT = MAX_ENCODED_VALUE
ACCUMULATOR_ZERO = ACCUMULATOR_LIMIT
ACCUMULATOR_BUFFER_MAX = 2 * ACCUMULATOR_LIMIT
MIN_ENCODED_VALUE = -ACCUMULATOR_LIMIT
REDSTONE_TICK_SECONDS = 0.1
STREAM_INTERVAL_REDSTONE_TICKS = 2
SHIFTER_FIRST_SLOT_REDSTONE_TICKS = 3
SHIFTER_CELL_REDSTONE_TICKS = 8
ForwardMode = Literal["exact", "ste", "relaxed"]


@dataclass(frozen=True)
class MinecraftLayerConfig:
    """One cyclic layer over complete four-neuron physical slices."""

    output_size: int
    weight_cycles: int
    activation_steps: int = ACTIVATION_STEPS
    active_output_size: int | None = None

    def __post_init__(self) -> None:
        if self.output_size <= 0 or self.output_size % NEURONS_PER_RAM_SLICE:
            raise ValueError("output_size must be a positive multiple of four")
        active_output_size = (
            self.output_size
            if self.active_output_size is None
            else self.active_output_size
        )
        if not 1 <= active_output_size <= self.output_size:
            raise ValueError("active_output_size must be in [1, output_size]")
        if self.weight_cycles <= 0:
            raise ValueError("weight_cycles must be positive")
        if not 1 <= self.activation_steps <= ACTIVATION_STEPS:
            raise ValueError(f"activation_steps must be in [1, {ACTIVATION_STEPS}]")


@dataclass(frozen=True)
class MinecraftNetworkConfig:
    """Physical network dimensions and training-time surrogate settings."""

    input_size: int
    layers: tuple[MinecraftLayerConfig, ...]
    input_max: int = ACTIVATION_STEPS
    accumulator_limit: int = ACCUMULATOR_LIMIT
    initial_weight_std: float = 0.8
    surrogate_temperature: float = 2.0

    def __post_init__(self) -> None:
        if self.input_size <= 0 or self.input_size % NEURONS_PER_RAM_SLICE:
            raise ValueError("input_size must be a positive multiple of four")
        if not self.layers:
            raise ValueError("at least one layer is required")
        physical_width = self.layers[0].output_size
        if self.input_size != physical_width:
            raise ValueError("input size must match the physical layer width")
        if any(layer.output_size != physical_width for layer in self.layers):
            raise ValueError("all layers must use the same physical output width")
        if not 1 <= self.input_max <= ACTIVATION_STEPS:
            raise ValueError(f"input_max must be in [1, {ACTIVATION_STEPS}]")
        if self.accumulator_limit <= 0:
            raise ValueError("accumulator_limit must be positive")

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["layers"] = [asdict(layer) for layer in self.layers]
        return result

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> MinecraftNetworkConfig:
        data = dict(values)
        data["layers"] = tuple(
            MinecraftLayerConfig(**layer)
            for layer in data["layers"]  # type: ignore[arg-type]
        )
        return cls(**data)  # type: ignore[arg-type]


def physical_order_logical_indices(size: int) -> Tensor:
    """Return logical neuron indices grouped as physical four-neuron slices."""
    if size <= 0 or size % NEURONS_PER_RAM_SLICE:
        raise ValueError("size must be a positive multiple of four")
    slice_count = size // NEURONS_PER_RAM_SLICE
    return torch.tensor(
        [
            temporal_slot * slice_count + physical_slice
            for physical_slice in range(slice_count)
            for temporal_slot in range(NEURONS_PER_RAM_SLICE)
        ],
        dtype=torch.long,
    )


def logical_order_physical_indices(size: int) -> Tensor:
    """Return physical neuron indices in logical temporal-major order."""
    physical_order = physical_order_logical_indices(size)
    result = torch.empty_like(physical_order)
    result[physical_order] = torch.arange(size)
    return result


def barrel_shifter_schedule(
    input_size: int,
    output_size: int | None = None,
    cycle_count: int | None = None,
    *,
    phase_cycles: int | None = None,
) -> Tensor:
    """Return the input seen by every neuron during each 8-RT cycle.

    Four temporal neurons share each vertical slice. In each local slice frame,
    a downward move is one 8-RT cycle and the bottom-to-top wrap is delayed by
    one 2-RT slot. The delayed fourth value becomes the carry for the following
    cycle, leaving one permanent circulating bubble. ``-1`` marks the bubble.
    """
    if input_size <= 0 or input_size % NEURONS_PER_RAM_SLICE:
        raise ValueError("input_size must be a positive multiple of four")
    if output_size is None:
        output_size = input_size
    if output_size != input_size:
        raise ValueError("input and output size must match the physical width")
    dense_cycles = input_size + 1
    if cycle_count is None:
        cycle_count = dense_cycles
    if not 1 <= cycle_count <= dense_cycles:
        raise ValueError(f"cycle_count must be in [1, {dense_cycles}]")

    if phase_cycles is None:
        phase_cycles = 0
    if phase_cycles < 0:
        raise ValueError("phase_cycles must be nonnegative")

    slice_count = input_size // NEURONS_PER_RAM_SLICE
    slices = [
        [
            temporal_slot * slice_count + physical_slice
            for temporal_slot in range(NEURONS_PER_RAM_SLICE)
        ]
        for physical_slice in range(slice_count)
    ]
    carry = -1

    def advance() -> None:
        nonlocal carry, slices
        bottom = slices[-1]
        next_slices = [[0] * NEURONS_PER_RAM_SLICE for _ in slices]
        next_slices[0] = [carry, *bottom[:-1]]
        for index in range(1, slice_count):
            next_slices[index] = slices[index - 1]
        carry = bottom[-1]
        slices = next_slices

    for _ in range(phase_cycles):
        advance()

    schedules = [[] for _ in range(output_size)]
    for _ in range(cycle_count):
        for output_index, schedule in enumerate(schedules):
            target_slice = output_index % slice_count
            temporal_slot = output_index // slice_count
            schedule.append(slices[target_slice][temporal_slot])
        advance()
    return torch.tensor(schedules, dtype=torch.long)


def barrel_shifter_connection_mask(
    input_size: int,
    output_size: int,
    cycle_count: int,
    *,
    phase_cycles: int | None = None,
) -> Tensor:
    """Return logical connections reached by a prefix of physical cycles."""
    schedule = barrel_shifter_schedule(
        input_size,
        output_size,
        cycle_count,
        phase_cycles=phase_cycles,
    )
    mask = torch.zeros((output_size, input_size), dtype=torch.bool)
    valid = schedule >= 0
    rows = torch.arange(output_size)[:, None].expand_as(schedule)
    mask[rows[valid], schedule[valid]] = True
    return mask


def _ste(hard: Tensor, soft: Tensor) -> Tensor:
    return soft + (hard - soft).detach()


class MinecraftLayer(nn.Module):
    """Ternary accumulation followed by a 15-threshold count activation."""

    def __init__(
        self,
        input_size: int,
        config: MinecraftLayerConfig,
        *,
        initial_weight_std: float,
        surrogate_temperature: float,
        shifter_phase_cycles: int | None = None,
        input_max: int = ACTIVATION_STEPS,
        accumulator_limit: int = ACCUMULATOR_LIMIT,
    ) -> None:
        super().__init__()
        if config.weight_cycles > input_size + 1:
            raise ValueError(
                f"weight_cycles {config.weight_cycles} exceeds the dense "
                f"schedule length {input_size + 1}"
            )
        self.input_size = input_size
        self.output_size = config.output_size
        self.active_output_size = (
            config.output_size
            if config.active_output_size is None
            else config.active_output_size
        )
        self.weight_cycles = config.weight_cycles
        self.activation_steps = config.activation_steps
        self.input_max = input_max
        self.accumulator_limit = accumulator_limit
        self.surrogate_temperature = float(surrogate_temperature)
        self.shifter_phase_cycles = shifter_phase_cycles
        self.quantization_progress = 1.0
        self.project_surrogate_support = False
        self.weight = nn.Parameter(
            torch.empty(config.output_size, input_size).normal_(std=initial_weight_std)
        )
        self.bias = nn.Parameter(torch.zeros(config.output_size))
        self.threshold = nn.Parameter(
            torch.empty(
                config.output_size,
                config.activation_steps - 1,
            )
        )
        active_outputs = torch.arange(config.output_size) < self.active_output_size
        self.register_buffer("active_output_mask", active_outputs, persistent=False)
        self.register_buffer(
            "connection_mask",
            barrel_shifter_connection_mask(
                input_size,
                config.output_size,
                self.weight_cycles,
                phase_cycles=shifter_phase_cycles,
            )
            & active_outputs[:, None],
            persistent=False,
        )
        self.reset_thresholds(input_max)

    def reset_thresholds(self, input_max: int) -> None:
        fan_in = int(self.connection_mask.sum(1).max().item())
        spread = max(4.0, fan_in**0.5 * input_max * 0.6)
        if self.activation_steps == 1:
            return
        initial = torch.linspace(
            0,
            min(2 * spread, MAX_ENCODED_VALUE),
            self.activation_steps + 1,
        )[1:-1]
        with torch.no_grad():
            self.threshold.copy_(initial.expand(self.output_size, -1))

    def discrete_weight(self) -> Tensor:
        discrete = self.weight.detach().clamp(-1, 1).round() * self.connection_mask
        bias = self.encoded_bias(rounded=True).detach()
        positive_limits = torch.div(
            self.accumulator_limit + bias.clamp(max=0),
            self.input_max,
            rounding_mode="floor",
        ).to(torch.long)
        negative_limits = torch.div(
            self.accumulator_limit - bias.clamp(min=0),
            self.input_max,
            rounding_mode="floor",
        ).to(torch.long)
        limits_by_sign = ((1, positive_limits), (-1, negative_limits))
        strengths = self.weight.detach().abs()
        for sign, limits in limits_by_sign:
            candidates = discrete == sign
            if bool((candidates.sum(1) <= limits).all()):
                continue
            limits = limits.clamp(0, self.input_size)
            maximum_limit = int(limits.max().item())
            if maximum_limit == 0:
                discrete[candidates] = 0
                continue
            ranked = (
                strengths.masked_fill(~candidates, -torch.inf)
                .topk(maximum_limit, dim=1)
                .indices
            )
            valid_rank = (
                torch.arange(maximum_limit, device=discrete.device)[None, :]
                < limits[:, None]
            )
            keep = torch.zeros_like(candidates)
            keep.scatter_(1, ranked, valid_rank)
            discrete[candidates & ~keep] = 0
        return discrete

    def projected_continuous_weight(self) -> Tensor:
        """Continuous weights with the same safe sign fan-in limits as inference."""
        values = self.weight.clamp(-1, 1) * self.connection_mask
        bias = self.encoded_bias(rounded=True).detach()
        limits_by_sign = (
            (
                1,
                torch.div(
                    self.accumulator_limit + bias.clamp(max=0),
                    self.input_max,
                    rounding_mode="floor",
                ),
            ),
            (
                -1,
                torch.div(
                    self.accumulator_limit - bias.clamp(min=0),
                    self.input_max,
                    rounding_mode="floor",
                ),
            ),
        )
        keep = torch.zeros_like(self.connection_mask)
        strengths = values.detach().abs()
        for sign, limits in limits_by_sign:
            candidates = values.detach() * sign > 0
            limits = limits.long().clamp(0, self.input_size)
            maximum = int(limits.max())
            if maximum == 0:
                continue
            indices = (
                strengths.masked_fill(~candidates, -torch.inf)
                .topk(maximum, dim=1)
                .indices
            )
            valid_rank = (
                torch.arange(maximum, device=values.device)[None, :] < limits[:, None]
            )
            selected = torch.zeros_like(candidates)
            selected.scatter_(1, indices, valid_rank)
            keep |= selected & candidates
        return values * keep

    def ordered_post_bias_thresholds(self, *, rounded: bool) -> Tensor:
        threshold = self.threshold.clamp(0, MAX_ENCODED_VALUE).sort(dim=1).values
        return threshold.round() if rounded else threshold

    def encoded_bias(self, *, rounded: bool) -> Tensor:
        """Return encodable biases, forcing inactive neurons permanently off."""
        bias = self.bias.clamp(MIN_ENCODED_VALUE, MAX_ENCODED_VALUE)
        bias = torch.where(
            self.active_output_mask,
            bias,
            torch.full_like(bias, MAX_ENCODED_VALUE),
        )
        return bias.round() if rounded else bias

    def ordered_threshold(self, *, rounded: bool) -> Tensor:
        """Return the bias and post-subtraction decision boundaries.

        Bias is threshold zero: activation first samples the residual after
        subtracting it. Every later threshold is then subtracted and sampled,
        so an output range of ``0..q`` requires thresholds zero through q-1.
        """
        bias = self.encoded_bias(rounded=rounded)
        post_bias = self.ordered_post_bias_thresholds(rounded=rounded)
        zero = torch.zeros(
            (post_bias.shape[0], 1),
            dtype=post_bias.dtype,
            device=post_bias.device,
        )
        return torch.cat((zero, post_bias), dim=1) + bias[:, None]

    def forward(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        clipped_weight = self.weight.clamp(-1, 1) * self.connection_mask
        hard_weight = self.discrete_weight()
        if self.project_surrogate_support and mode != "exact":
            projected = self.projected_continuous_weight()
            # Feasible forward support, but STE gradients can grow a currently
            # inactive connection into the top-k set rather than freezing it.
            clipped_weight = clipped_weight + (projected - clipped_weight).detach()
        if mode == "exact":
            weight = hard_weight
        elif mode == "ste":
            weight = (
                clipped_weight
                + self.quantization_progress * (hard_weight - clipped_weight).detach()
            )
        elif mode == "relaxed":
            weight = clipped_weight
        else:
            raise ValueError(f"unknown forward mode: {mode}")

        preactivation = inputs @ weight.T
        soft_threshold = self.ordered_threshold(rounded=False)
        # RAM encodes the bias and post-subtraction thresholds separately.
        hard_threshold = self.ordered_threshold(rounded=True)
        if mode == "exact":
            return (
                (preactivation.unsqueeze(-1) > hard_threshold).sum(-1).to(inputs.dtype)
            )

        temperature = max(self.surrogate_temperature, 1e-3)
        soft = torch.sigmoid(
            (preactivation.unsqueeze(-1) - soft_threshold) / temperature
        ).sum(-1)
        if mode == "relaxed":
            return soft
        hard = (preactivation.unsqueeze(-1) > hard_threshold).sum(-1).to(inputs.dtype)
        return soft + self.quantization_progress * (hard - soft).detach()

    @torch.no_grad()
    def clamp_parameters_(self) -> MinecraftLayer:
        """Keep trainable parameters inside the directly encodable domain."""
        self.weight.clamp_(-1.25, 1.25)
        self.bias.clamp_(MIN_ENCODED_VALUE, MAX_ENCODED_VALUE)
        self.threshold.clamp_(0, MAX_ENCODED_VALUE)
        return self

    @torch.no_grad()
    def project_(self) -> MinecraftLayer:
        self.weight.copy_(self.discrete_weight())
        self.bias.copy_(self.encoded_bias(rounded=True))
        self.threshold.copy_(self.ordered_post_bias_thresholds(rounded=True))
        return self

    def physicality(self, input_max: int) -> dict[str, int | float]:
        weight = self.discrete_weight()
        active = weight != 0
        positive_fan_in = (weight > 0).sum(1)
        negative_fan_in = (weight < 0).sum(1)
        maximum_signal = int(
            torch.maximum(positive_fan_in, negative_fan_in).max().item() * input_max
        )
        positive_signal = positive_fan_in * input_max
        negative_signal = negative_fan_in * input_max
        bias = self.encoded_bias(rounded=True)
        maximum_post_bias_signal = int(
            torch.maximum(
                positive_signal - bias.clamp(max=0),
                negative_signal + bias.clamp(min=0),
            )
            .max()
            .item()
        )
        thresholds = self.ordered_threshold(rounded=True)
        post_bias = self.ordered_post_bias_thresholds(rounded=True)
        subtractions = torch.empty_like(post_bias)
        if post_bias.shape[1]:
            subtractions[:, 0] = post_bias[:, 0]
            subtractions[:, 1:] = post_bias[:, 1:] - post_bias[:, :-1]
            subtraction_min = int(subtractions.min().item())
            subtraction_max = int(subtractions.max().item())
        else:
            subtraction_min = 0
            subtraction_max = 0
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "active_output_size": self.active_output_size,
            "shifter_phase_cycles": self.shifter_phase_cycles,
            "weight_cycles": self.weight_cycles,
            "activation_steps": self.activation_steps,
            "connection_slots": int(self.connection_mask.sum().item()),
            "active_output_connection_slots": int(self.connection_mask.sum().item()),
            "active_connections": int(active.sum().item()),
            "active_fraction": float(
                active.sum().item() / max(int(self.connection_mask.sum().item()), 1)
            ),
            "max_active_fan_in": int(active.sum(1).max().item()),
            "maximum_signal": maximum_signal,
            "maximum_post_bias_signal": maximum_post_bias_signal,
            "threshold_min": int(thresholds.min().item()),
            "threshold_max": int(thresholds.max().item()),
            "bias_min": int(bias.min().item()),
            "bias_max": int(bias.max().item()),
            "subtraction_min": subtraction_min,
            "subtraction_max": subtraction_max,
            "ram_encodable": bool(
                (bias >= MIN_ENCODED_VALUE).all()
                and (bias <= MAX_ENCODED_VALUE).all()
                and (subtractions >= MIN_ENCODED_VALUE).all()
                and (subtractions <= MAX_ENCODED_VALUE).all()
            ),
        }


class MinecraftNetwork(nn.Module):
    """A stack of exact streamed Minecraft layers."""

    artifact_format = "mcnn.minecraft_network.v1"

    def __init__(self, config: MinecraftNetworkConfig) -> None:
        super().__init__()
        self.config = config
        layers = []
        input_size = config.input_size
        input_max = config.input_max
        for layer_index, layer_config in enumerate(config.layers):
            shifter_phase_cycles = (
                input_size // NEURONS_PER_RAM_SLICE if layer_index == 0 else 1
            )
            layers.append(
                MinecraftLayer(
                    input_size,
                    layer_config,
                    initial_weight_std=config.initial_weight_std,
                    surrogate_temperature=config.surrogate_temperature,
                    shifter_phase_cycles=shifter_phase_cycles,
                    input_max=input_max,
                    accumulator_limit=config.accumulator_limit,
                )
            )
            input_size = layer_config.output_size
            input_max = layer_config.activation_steps
        self.layers = nn.ModuleList(layers)

    def forward(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.config.input_size:
            raise ValueError(f"expected [batch, {self.config.input_size}] inputs")
        values = inputs
        for layer in self.layers:
            values = layer(values, mode=mode)
        return values

    @torch.no_grad()
    def project_(self) -> MinecraftNetwork:
        for layer in self.layers:
            layer.project_()
        return self

    def save(self, path: str | Path) -> Path:
        """Save a task-independent network artifact for ROM export."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": self.artifact_format,
                "config": self.config.to_dict(),
                "state_dict": self.state_dict(),
            },
            output,
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> MinecraftNetwork:
        """Load an artifact written by :meth:`save`."""
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if artifact.get("format") != cls.artifact_format:
            raise ValueError("unsupported MinecraftNetwork artifact format")
        network = cls(MinecraftNetworkConfig.from_dict(artifact["config"]))
        network.load_state_dict(artifact["state_dict"])
        return network

    def physicality(self) -> dict[str, object]:
        rows = []
        input_max = self.config.input_max
        for layer in self.layers:
            rows.append(layer.physicality(input_max))
            input_max = layer.activation_steps
        return {
            "neurons_per_ram_slice": NEURONS_PER_RAM_SLICE,
            "activation_steps": ACTIVATION_STEPS,
            "accumulator_limit": self.config.accumulator_limit,
            "layers": rows,
            "active_connections": sum(int(row["active_connections"]) for row in rows),
            "connection_slots": sum(int(row["connection_slots"]) for row in rows),
            "maximum_signal": max(int(row["maximum_signal"]) for row in rows),
            "maximum_post_bias_signal": max(
                int(row["maximum_post_bias_signal"]) for row in rows
            ),
            "within_accumulator_limit": all(
                int(row["maximum_signal"]) <= self.config.accumulator_limit
                and int(row["maximum_post_bias_signal"])
                <= self.config.accumulator_limit
                and bool(row["ram_encodable"])
                for row in rows
            ),
        }

    def timing(
        self,
        *,
        batch_size: int = 1,
        include_input_handoff: bool = False,
        include_output_handoff: bool = False,
    ) -> dict[str, object]:
        """Return exact scheduled timing for the streamed physical network.

        Inputs are assumed to be preloaded and final outputs read in place by
        default. Handoffs between layers are mandatory. The two-RT stream
        interval describes datapath utilization, not complete evaluations.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        layers: list[dict[str, int]] = []
        first_result = SHIFTER_CELL_REDSTONE_TICKS if include_input_handoff else 0
        last_layer = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            weight_events = layer.weight_cycles
            accumulation = SHIFTER_CELL_REDSTONE_TICKS * weight_events
            bias_events = NEURONS_PER_RAM_SLICE
            threshold_events = layer.activation_steps - 1
            activation = (
                STREAM_INTERVAL_REDSTONE_TICKS * bias_events
                + SHIFTER_CELL_REDSTONE_TICKS * threshold_events
            )
            handoff = (
                SHIFTER_CELL_REDSTONE_TICKS
                if index < last_layer or include_output_handoff
                else 0
            )
            layer_total = accumulation + activation + handoff
            first_result += layer_total
            layers.append(
                {
                    "weight_events": weight_events,
                    "accumulation_redstone_ticks": accumulation,
                    "bias_events": bias_events,
                    "threshold_events": threshold_events,
                    "activation_redstone_ticks": activation,
                    "handoff_redstone_ticks": handoff,
                    "total_redstone_ticks": layer_total,
                }
            )
        batch_tail = first_result * (batch_size - 1)
        last_result = first_result + batch_tail
        physical_width = self.layers[0].output_size
        parallel_slices = physical_width // 4
        return {
            "redstone_tick_seconds": REDSTONE_TICK_SECONDS,
            "stream_interval_redstone_ticks": STREAM_INTERVAL_REDSTONE_TICKS,
            "physical_width": physical_width,
            "parallel_four_neuron_slices": parallel_slices,
            "streamed_multiply_accumulates_per_second": parallel_slices
            / (STREAM_INTERVAL_REDSTONE_TICKS * REDSTONE_TICK_SECONDS),
            "batch_size": batch_size,
            "layers": layers,
            "first_result_redstone_ticks": first_result,
            "first_result_seconds": first_result * REDSTONE_TICK_SECONDS,
            "batch_tail_redstone_ticks": batch_tail,
            "last_result_redstone_ticks": last_result,
            "last_result_seconds": last_result * REDSTONE_TICK_SECONDS,
        }
