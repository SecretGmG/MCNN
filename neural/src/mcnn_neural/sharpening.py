"""Progressively sharpen binary layers and quantize to folded integer constraints."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mcnn_binary.v2.folded import MAX, row_bias_limits
from torch import nn
from torch.nn import functional as F

from .builder import BinaryAffine, MonotonicActivation, Network, Signal


@dataclass(frozen=True)
class SharpeningSchedule:
    warmup: float = 0.20
    finish: float = 0.75
    quantize_start: float = 0.70
    quantize_finish: float = 0.85

    def activation(self, progress, index, count):
        """Sharpen earlier layers first, keeping a final strictly binary phase."""
        span = (self.finish - self.warmup) / count
        return min(1.0, max(0.0, (progress - self.warmup - index * span) / span))

    def quantization(self, progress):
        return min(
            1.0,
            max(
                0.0,
                (progress - self.quantize_start)
                / (self.quantize_finish - self.quantize_start),
            ),
        )


def _encoded_row(weight, bias, thresholds, scale, slopes, row):
    integers = torch.round(weight * scale).long().tolist()
    encoded_thresholds = torch.round(thresholds * scale).long().tolist()
    encoded_bias = round(float(bias) * scale) - encoded_thresholds[0]
    physical = [
        15 - slope * value for slope, value in zip(slopes, integers, strict=True)
    ]
    if any(value < 0 or value > MAX for value in physical):
        return None
    try:
        low, high = row_bias_limits(physical, row)
    except ValueError:
        return None
    gaps = [
        right - left for left, right in zip(encoded_thresholds, encoded_thresholds[1:])
    ]
    if not low <= encoded_bias <= high or any(not 0 <= gap <= MAX for gap in gaps):
        return None
    return integers, round(float(bias) * scale), encoded_thresholds


def maximum_row_scale(weight, bias, thresholds, slopes, row):
    """Find a safe row scale to integer resolution, accounting for both folded sources."""
    magnitude = weight.abs()
    peak = float(magnitude.max())
    outbound = float(magnitude[::2].sum())
    difference = (
        float(magnitude[::2].sum() - magnitude[1::2].sum()) if row % 2 == 0 else 0.0
    )
    effective_bias = float(bias - thresholds[0])
    denominator = (difference - effective_bias, effective_bias - difference + outbound)
    base_cost = 15 * ((len(weight) + 1) // 2)
    caps = []
    if outbound:
        caps.append((MAX - base_cost - 1) / outbound)
    if peak:
        caps.append((MAX - 15) / peak)
    if denominator[0] > 0:
        caps.append(MAX / denominator[0])
    if denominator[1] > 0:
        caps.append((MAX - base_cost - 1) / denominator[1])
    largest_gap = float(thresholds.diff().max()) if len(thresholds) > 1 else 0.0
    if largest_gap > 0:
        caps.append(MAX / largest_gap)
    # Constant-zero rows have no meaningful numerical precision.
    if not caps:
        return 1.0
    candidate = max(1.0, min(caps))
    # Leave enough integer units for worst-case rounding at every shelf and source.
    reserve = len(weight) + len(thresholds) + 4
    trial = candidate * max(0.0, (MAX - reserve) / MAX)
    if _encoded_row(weight, bias, thresholds, trial, slopes, row) is None:
        raise ValueError(
            "restricted row does not satisfy its claimed signs and rail bounds"
        )
    # Resolve the remaining interval using actual rounded shelf values.
    left, right = trial, candidate * (MAX + reserve) / MAX
    for _ in range(36):
        if right - left < 0.25:
            break
        middle = (left + right) / 2
        if _encoded_row(weight, bias, thresholds, middle, slopes, row) is None:
            right = middle
        else:
            left = middle
    assert _encoded_row(weight, bias, thresholds, left, slopes, row) is not None
    return left * (MAX - reserve) / MAX


class SharpenedLayer(nn.Module):
    def __init__(self, layout, *, restricted, hidden, carry_width=0, raw_output=False):
        super().__init__()
        self.layout = layout
        self.restricted = restricted
        self.hidden = hidden
        self.raw_output = raw_output
        self.carry_width = carry_width
        width = len(layout.inputs)
        self.register_buffer("order", torch.tensor(layout.inputs))
        self.register_buffer(
            "polarity", -torch.tensor(layout.slopes(), dtype=torch.float64)
        )
        self.weight = nn.Parameter(
            torch.randn(layout.outputs, width, dtype=torch.float64) * 0.10
        )
        self.bias = nn.Parameter(
            torch.full((layout.outputs,), -0.08 if hidden else 0.8, dtype=torch.float64)
        )
        self.gaps = nn.Parameter(
            torch.full(
                (layout.outputs, layout.output_max - 1), 0.16, dtype=torch.float64
            )
        )
        with torch.no_grad():
            if restricted:
                self.weight.copy_(self.weight.abs() * self.polarity)

    @torch.no_grad()
    def project(self):
        self.weight.clamp_(-1, 1)
        if self.restricted:
            self.weight.copy_(self.polarity * (self.polarity * self.weight).clamp(0, 1))
        if self.hidden:
            self.bias.clamp_(max=0)
        self.gaps.clamp_(min=0, max=2)
        if self.carry_width:
            self.weight[: self.carry_width].zero_()
            indices = torch.arange(self.carry_width)
            self.weight[indices, self.order.argsort()[: self.carry_width]] = 0.4
            self.bias[: self.carry_width] = -0.2

    def approximate_scales(self):
        """Vectorized conservative scales for the high-precision training phase."""
        magnitude = self.weight.detach().abs()
        peak = magnitude.amax(1)
        outbound = magnitude[:, ::2].sum(1)
        difference = outbound - magnitude[:, 1::2].sum(1)
        difference[1::2] = 0
        bias = self.bias.detach()
        base_cost = 15 * (magnitude.shape[1] // 2)
        slack = magnitude.shape[1] + self.layout.output_max + 4

        def capacity(available, demand):
            return torch.where(
                demand > 0, available / demand.clamp_min(1e-30), torch.inf
            )

        scales = torch.minimum(
            capacity(MAX - 15 - slack, peak),
            torch.minimum(
                capacity(MAX - slack, difference - bias),
                capacity(MAX - base_cost - 1 - slack, bias - difference + outbound),
            ),
        )
        scales = torch.minimum(scales, capacity(MAX - base_cost - 1 - slack, outbound))
        if self.gaps.shape[1]:
            scales = torch.minimum(
                scales, capacity(MAX - slack, self.gaps.detach().amax(1))
            )
        scales = torch.where(scales.isfinite(), scales, 1.0)
        scales[: self.carry_width] = 15
        return scales

    def five_bit_scales(self):
        peak = self.weight.detach().abs().amax(1)
        scales = torch.where(peak > 0, 15 / peak.clamp_min(1e-30), 15)
        # Constant rows and unusually large offsets still obey source bounds.
        offset = 1 + self.bias.detach().abs() + self.gaps.detach().sum(1)
        cap = (MAX - 30 * self.weight.shape[1] - 2) / offset
        return torch.minimum(scales, cap)

    def raw_parameters(self):
        # A shared offset keeps every possible binary-input score nonnegative.
        # It cancels in softmax and never changes move ordering.
        offset = (
            -(self.bias.detach() + self.weight.detach().clamp(max=0).sum(1))
        ).max().clamp(min=0) + 1
        return self.weight, self.bias + offset

    def raw_scale(self):
        weight, bias = self.raw_parameters()
        if not self.restricted:
            return (15 / weight.detach().abs().max().clamp_min(1e-30)).detach()
        magnitude = weight.detach().abs()
        outbound = magnitude[:, ::2].sum(1)
        difference = outbound - magnitude[:, 1::2].sum(1)
        difference[1::2] = 0
        demands = torch.stack(
            (
                magnitude.amax(1),
                outbound,
                difference - bias.detach(),
                bias.detach() - difference + outbound,
            )
        )
        # Common conservative scale, with headroom for every rounded source/rail.
        return (
            (MAX - 30 * weight.shape[1] - 100) / demands.max().clamp_min(1e-30)
        ).detach()

    def raw_forward(self, inputs, quantization):
        weight, bias = self.raw_parameters()
        scale = self.raw_scale()
        if quantization:
            weight = (
                weight
                + quantization * ((weight * scale).round() / scale - weight).detach()
            )
            bias = (
                bias + quantization * ((bias * scale).round() / scale - bias).detach()
            )
        return F.linear(inputs.index_select(1, self.order), weight, bias)

    def row_scales(self):
        if self.raw_output:
            return self.raw_scale().expand_as(self.bias)

        if not self.restricted:
            return self.five_bit_scales()
        thresholds = F.pad(self.gaps.detach().cumsum(1), (1, 0))
        slopes = self.layout.slopes()
        scales = []
        for row in range(len(self.bias)):
            if row < self.carry_width:
                scales.append(15.0)
            else:
                scales.append(
                    maximum_row_scale(
                        self.weight[row].detach(),
                        self.bias[row].detach(),
                        thresholds[row],
                        slopes[row],
                        row,
                    )
                )
        return torch.tensor(scales, dtype=torch.float64)

    def forward(self, inputs, *, hardness, quantization, carry_values=None):
        if self.raw_output:
            return self.raw_forward(inputs, quantization)
        scale = torch.ones_like(self.bias)
        if quantization:
            if self.restricted:
                scale = (
                    self.approximate_scales() if self.training else self.row_scales()
                )
            else:
                scale = self.five_bit_scales()
        thresholds = F.pad(self.gaps.cumsum(1), (1, 0))
        weight, bias = self.weight, self.bias
        if quantization:
            qweight = (weight * scale[:, None]).round() / scale[:, None]
            qbias = (bias * scale).round() / scale
            qthreshold = (thresholds * scale[:, None]).round() / scale[:, None]
            weight = weight + quantization * (qweight - weight).detach()
            bias = bias + quantization * (qbias - bias).detach()
            thresholds = thresholds + quantization * (qthreshold - thresholds).detach()
        margin = (
            F.linear(inputs.index_select(1, self.order), weight, bias).unsqueeze(-1)
            - thresholds
        )
        # Clipped linear communication becomes a hard step layer by layer.
        radius = 0.65 * (1 - hardness) + 0.035
        soft = (margin / (2 * radius) + 0.5).clamp(0, 1).sum(-1)
        if hardness >= 1:
            if quantization == 1:
                # Compare in integer units to keep exact zeros from crossing a
                # threshold due to floating-point division by a row scale.
                units = F.linear(
                    inputs.index_select(1, self.order),
                    (self.weight * scale[:, None]).round(),
                    (self.bias * scale).round(),
                )
                raw_thresholds = (
                    F.pad(self.gaps.cumsum(1), (1, 0)) * scale[:, None]
                ).round()
                hard = (units.unsqueeze(-1) > raw_thresholds).double().sum(-1)
            else:
                hard = (margin > 0).double().sum(-1)
            output = soft + (hard - soft).detach() if self.training else hard
        else:
            output = soft
        if self.carry_width:
            output = torch.cat((carry_values, output[:, self.carry_width :]), dim=1)
        return output


class SharpenedNetwork(nn.Module):
    def __init__(self, layout, *, carry_width=0, raw_output=False):
        super().__init__()
        self.layout = layout
        self.carry_width = carry_width
        self.layers = nn.ModuleList(
            SharpenedLayer(
                layer,
                restricted=layer.full_weight_range,
                hidden=index < len(layout.layers) - 1,
                carry_width=carry_width if index < len(layout.layers) - 1 else 0,
                raw_output=raw_output and index == len(layout.layers) - 1,
            )
            for index, layer in enumerate(layout.layers)
        )
        self.project()

    @torch.no_grad()
    def project(self):
        for layer in self.layers:
            layer.project()

    def hidden(self, inputs, *, progress, schedule):
        values = inputs.double().flatten(1)
        original = values[:, : self.carry_width]
        count = len(self.layers)
        for index, layer in enumerate(self.layers[:-1]):
            values = layer(
                values,
                hardness=schedule.activation(progress, index, count),
                quantization=schedule.quantization(progress),
                carry_values=original,
            )
        return values

    def forward(self, inputs, *, progress=1.0, schedule=SharpeningSchedule()):
        values = self.hidden(inputs, progress=progress, schedule=schedule)
        return self.layers[-1](
            values,
            hardness=schedule.activation(
                progress, len(self.layers) - 1, len(self.layers)
            ),
            quantization=schedule.quantization(progress),
        )

    @torch.no_grad()
    def to_network(self, name, metadata, *, output_width=None):
        network = Network(Signal(self.layout.widths[0]), name=name, metadata=metadata)
        stats = []
        for index, layer in enumerate(self.layers):
            scale = layer.row_scales()
            w, b = (
                layer.raw_parameters()
                if layer.raw_output
                else (layer.weight, layer.bias)
            )
            weight = (w * scale[:, None]).round().long()
            bias = (b * scale).round().long()
            thresholds = (
                (F.pad(layer.gaps.cumsum(1), (1, 0)) * scale[:, None]).round().long()
            )
            if layer.raw_output:
                thresholds = torch.zeros((len(bias), 1), dtype=torch.long)
            weight = weight[:, layer.order.argsort()]
            if output_width is not None and index == len(self.layers) - 1:
                weight[output_width:] = 0
                bias[output_width:] = 0
                thresholds[output_width:] = 0
            network.add(
                BinaryAffine(
                    f"layer{index}.affine",
                    tuple(map(tuple, weight.tolist())),
                    tuple(bias.tolist()),
                )
            )
            network.add(
                MonotonicActivation(
                    f"layer{index}.activation", tuple(map(tuple, thresholds.tolist()))
                )
            )
            stats.append(scale.tolist())
        if self.layers[-1].raw_output:
            network.metadata.update(readout="raw", output_score_scale=stats[-1][0])
        network.metadata["quantization_scales"] = stats
        return network
