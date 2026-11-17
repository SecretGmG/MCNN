"""Quantization-aware training for the weights a folded layout can encode."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mcnn_binary.v2.folded import MAX, rail_bias_interval
from mcnn_binary.v2.stack import LayerLayout, StackLayout

from .builder import BinaryAffine, MonotonicActivation, Network, Signal
from .folded import binary_stages, idle_low_network


class FoldedAffine(nn.Module):
    def __init__(self, layout: LayerLayout, *, idle_low: bool):
        super().__init__()
        self.layout = layout
        self.idle_low = idle_low
        self.register_buffer("order", torch.tensor(layout.inputs))
        self.register_buffer("slope", torch.tensor(layout.slopes(), dtype=torch.float64))
        self.weight = nn.Parameter(torch.empty_like(self.slope).normal_(0, 3))
        self.bias = nn.Parameter(torch.zeros(layout.outputs, dtype=torch.float64))
        gaps = torch.full((layout.outputs, layout.output_max - 1), 3.0, dtype=torch.float64)
        self.gaps = nn.Parameter(gaps) if layout.output_max == 15 else gaps

    def integers(self):
        # Quantize in shelf coordinates. Scale only the outbound excess
        # when it would exhaust the shared rail, preserving the free side.
        strength = (15 - self.slope * self.weight.round()).clamp(0, self.layout.max_weight_shelf)
        outbound = strength[:, ::2]
        excess = (outbound - 15).clamp_min(0)
        total = excess.sum(dim=1, keepdim=True).clamp_min(1)
        budget = self.layout.outbound_excess_budget
        # Multiplication is in float64, and the sum of floored terms stays
        # inside the integer budget even when this row needs projection.
        excess = (excess * (budget / total).clamp(max=1)).floor()
        strength = strength.clone()
        strength[:, ::2] = outbound.clamp(max=15) + excess
        idle = strength.clone()
        idle[1::2] = 15
        difference = idle[:, ::2].sum(1) - idle[:, 1::2].sum(1)
        max_cost = strength[:, ::2].clamp_min(15).sum(1)
        lower, upper = rail_bias_interval(difference, max_cost)
        if self.idle_low:
            upper = upper.clamp(max=0)
        bias = self.bias.round().clamp(min=lower, max=upper)
        gaps = self.gaps.round().clamp(0, MAX)
        return (15 - strength) * self.slope, bias, gaps

    def forward(self, inputs):
        weights, bias, gaps = self.integers()
        weights = weights.detach() + (self.weight - self.weight.detach())
        bias = bias.detach() + (self.bias - self.bias.detach())
        scores = F.linear(inputs.index_select(1, self.order), weights, bias)
        thresholds = F.pad(gaps.detach().cumsum(1), (1, 0))
        if self.layout.output_max == 15:
            grad_gaps = self.gaps - self.gaps.detach()
            thresholds = thresholds + F.pad(grad_gaps.cumsum(1), (1, 0))
        margin = scores.unsqueeze(-1) - thresholds
        hard = (margin > 0).sum(dim=-1, dtype=torch.float64)
        if not self.training:
            return hard
        soft = (margin / 4).sigmoid().sum(-1)
        return hard + (soft - soft.detach())


class FoldedNetwork(nn.Module):
    def __init__(self, layout: StackLayout):
        super().__init__()
        self.layout = layout
        self.layers = nn.ModuleList(
            FoldedAffine(layer, idle_low=i < len(layout.layers) - 1)
            for i, layer in enumerate(layout.layers)
        )

    def forward(self, inputs):
        values = inputs.flatten(1).to(dtype=torch.float64)
        for layer in self.layers:
            values = layer(values)
        return values

    @torch.no_grad()
    def initialize_from(self, network: Network, *, clip_weights: bool = False):
        stages = binary_stages(idle_low_network(network))
        for layer, (affine, activation) in zip(self.layers, stages, strict=True):
            if (
                len(affine.weights) != layer.layout.outputs
                or len(affine.weights[0]) != len(layer.layout.inputs)
                or len(activation.thresholds[0]) != layer.layout.output_max
            ):
                raise ValueError("warm-start checkpoint does not match the folded layout")
            layer.weight.copy_(torch.tensor(affine.weights)[:, layer.order])
            if clip_weights and not layer.layout.full_weight_range:
                layer.weight.clamp_(-15, 15)
            thresholds = torch.tensor(activation.thresholds)
            layer.bias.copy_(torch.tensor(affine.bias) - thresholds[:, 0])
            layer.gaps.copy_(thresholds.diff(dim=1))
            actual_weight, actual_bias, actual_gaps = layer.integers()
            if not all(torch.equal(a, b) for a, b in zip(
                (actual_weight, actual_bias, actual_gaps), (layer.weight, layer.bias, layer.gaps)
            )):
                raise ValueError("warm-start checkpoint exceeds the folded rail constraints")

    @torch.no_grad()
    def to_network(self, name: str, metadata: dict) -> Network:
        network = Network(Signal(self.layout.widths[0]), name=name, metadata=metadata)
        for i, layer in enumerate(self.layers):
            weight, bias, gaps = layer.integers()
            weight = weight[:, layer.order.argsort()].to(torch.int64)
            thresholds = F.pad(gaps.to(torch.int64).cumsum(dim=1), (1, 0))
            network.add(BinaryAffine(
                f"layer{i}.affine", tuple(map(tuple, weight.tolist())), tuple(bias.long().tolist())
            ))
            network.add(MonotonicActivation(
                f"layer{i}.activation", tuple(map(tuple, thresholds.tolist()))
            ))
        return network
