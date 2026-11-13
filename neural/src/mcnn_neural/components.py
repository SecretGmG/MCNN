"""Reusable physical binary stacks, shared sliding windows and ternary heads."""

from __future__ import annotations

import torch
from mcnn.minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)
from mcnn_binary import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig
from torch import nn
from torch.nn import functional as F

M = (1 << 31) - 1


class BinaryStack(nn.Module):
    def __init__(self, sizes: tuple[int, ...], output_max: int = 15):
        super().__init__()
        configs = tuple(
            BinaryLayerConfig(
                size,
                activation="binary_step"
                if i < len(sizes) - 2 or output_max == 1
                else "bounded_integer",
                output_max=output_max,
            )
            for i, size in enumerate(sizes[1:])
        )
        self.core = BinaryNetwork(
            BinaryNetworkConfig(
                sizes[0],
                configs,
                input_max=1,
                weight_mode="bookshelf",
                bias_min=-M,
                initial_weight_std=0.9,
                surrogate_temperature=1.0,
            )
        )
        self.sizes, self.output_max = sizes, output_max
        with torch.no_grad():
            for layer in self.core.layers:
                midpoint = (
                    0.0 if layer.config.activation == "binary_step" else output_max / 2
                )
                layer.bias.copy_(-0.5 * layer.discrete_weight().sum(1) + midpoint)

    def forward(self, inputs, mode="exact"):
        values = self.core(inputs, mode=mode)
        # The legacy relaxed analog surrogate is unbounded. Model components
        # exchanged between stages must still respect their declared signal range.
        return values.clamp(0, self.output_max) if mode == "relaxed" else values

    def preactivation(self, inputs, mode="exact"):
        """Return the final signed affine sum without its configured activation."""
        if inputs.ndim != 2 or inputs.shape[1] != self.sizes[0]:
            raise ValueError("binary stack input shape mismatch")
        if not torch.isfinite(inputs).all() or (inputs < 0).any() or (inputs > 1).any():
            raise ValueError("binary stack inputs must be in [0,1]")
        if mode != "relaxed" and not torch.equal(inputs, inputs.round()):
            raise ValueError("hard preactivation requires binary inputs")
        values = inputs.to(self.core.layers[0].weight.dtype)
        for layer in self.core.layers[:-1]:
            values = layer(values, mode)
        return self.core.layers[-1].preactivation(values, mode)

    def latency_rt(self, first_tail=False):
        return sum(
            (8 if i == 0 and first_tail else size + 8)
            for i, size in enumerate(self.sizes[:-1])
        )

    @torch.no_grad()
    def constrain_(self):
        for layer in self.core.layers:
            layer.weight.copy_(layer.bounded_weight())
            weights = layer.discrete_weight()
            active = weights != 0
            even = torch.arange(len(weights), device=weights.device) % 2 == 0
            offset = torch.where(
                even, ((15 + weights) * active).sum(1), active.sum(1) * 15
            )
            lower = (-offset).clamp(min=-M)
            upper = M - offset
            if (lower > upper).any():
                raise ValueError("binary row cannot fit compensated i32 bias")
            layer.bias.copy_(layer.bias.clamp(min=lower, max=upper))

    def physicality(self):
        rows = []
        for layer in self.core.layers:
            weights = layer.discrete_weight().detach().to(torch.int64)
            bias = layer.discrete_bias().detach().to(torch.int64)
            active = weights != 0
            even = torch.arange(len(weights), device=weights.device) % 2 == 0
            constants = 15 + torch.where(even[:, None], weights, -weights)
            offset = torch.where(even, (constants * active).sum(1), active.sum(1) * 15)
            starting = bias + offset
            values = constants[active]
            valid = bool(
                ((starting >= 0) & (starting <= M)).all()
                and ((values >= 0) & (values <= M)).all()
            )
            rows.append(
                {
                    "input": weights.shape[1],
                    "output": weights.shape[0],
                    "constant_min": int(values.min()) if values.numel() else 0,
                    "constant_max": int(values.max()) if values.numel() else 0,
                    "starting_min": int(starting.min()),
                    "starting_max": int(starting.max()),
                    "valid": valid,
                }
            )
        return {"valid": all(r["valid"] for r in rows), "layers": rows}


class WindowNetwork(nn.Module):
    """One shared network evaluated at configurable valid spatial positions."""

    def __init__(
        self,
        channels: int,
        kernel: tuple[int, int],
        hidden: int,
        outputs: int,
        output_max=1,
        *,
        stride: tuple[int, int] = (1, 1),
        hidden_sizes: tuple[int, ...] | None = None,
    ):
        super().__init__()
        if any(
            type(v) is not int or v < 1 for v in (*kernel, *stride, channels, outputs)
        ):
            raise ValueError(
                "kernel, stride, channels and outputs must be positive integers"
            )
        self.kernel, self.stride = kernel, stride
        hidden_sizes = (hidden,) if hidden_sizes is None else tuple(hidden_sizes)
        if any(type(v) is not int or v < 1 for v in hidden_sizes):
            raise ValueError("hidden widths must be positive integers")
        self.network = BinaryStack(
            (channels * kernel[0] * kernel[1], *hidden_sizes, outputs), output_max
        )
        self.outputs = outputs

    def forward(self, images, mode="exact"):
        batch, _, height, width = images.shape
        windows = F.unfold(
            images, kernel_size=self.kernel, stride=self.stride
        ).transpose(1, 2)
        encoded = self.network(windows.reshape(-1, windows.shape[-1]), mode=mode)
        h, w = self.output_shape(height, width)
        return (
            encoded.reshape(batch, h * w, self.outputs)
            .transpose(1, 2)
            .reshape(batch, self.outputs, h, w)
        )

    def output_shape(self, height, width):
        if height < self.kernel[0] or width < self.kernel[1]:
            raise ValueError("kernel exceeds feature map")
        return tuple(
            (v - k) // s + 1
            for v, k, s in zip((height, width), self.kernel, self.stride, strict=True)
        )

    def latency_rt(self, height, width):
        h, w = self.output_shape(height, width)
        windows = h * w
        return 2 * windows + self.network.latency_rt(first_tail=True)


class TernaryHead(nn.Module):
    def __init__(
        self, width, input_max, cycles: tuple[int, ...], caps: tuple[int, ...], indices
    ):
        super().__init__()
        self.core = MinecraftNetwork(
            MinecraftNetworkConfig(
                input_size=width,
                input_max=input_max,
                initial_weight_std=0.8,
                surrogate_temperature=1.0,
                layers=tuple(
                    MinecraftLayerConfig(width, c, activation_steps=q)
                    for c, q in zip(cycles, caps, strict=True)
                ),
            )
        )
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))
        self.width = width

    def forward(self, inputs, mode="exact"):
        if inputs.ndim != 2 or inputs.shape[1] > self.width:
            raise ValueError("ternary inputs exceed physical width")
        values = inputs.to(torch.float32)
        values = F.pad(values, (0, self.width - values.shape[1]))
        outputs = self.core(values, mode=mode)
        return outputs[:, self.indices]

    def latency_rt(self):
        return self.core.timing(
            include_input_handoff=True, include_output_handoff=True
        )["first_result_redstone_ticks"]

    @torch.no_grad()
    def constrain_(self):
        for layer in self.core.layers:
            layer.clamp_parameters_()
            # Forward clips at +/-1. Shadows outside that interval have zero
            # gradient and cannot recover, even though +/-1.25 is encodable.
            layer.weight.clamp_(-1, 1)
