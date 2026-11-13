"""Parallel local pooling compiled to binary sums and arbitrary output functions.

Max pooling encodes the entire tuple as a radix-2**bits integer and decodes its
maximum. Mean pooling sums integer codes, then applies learned integer thresholds.
Every local output has its own engine; timing includes every bit/complement input.
"""

import torch
from torch import nn
from torch.nn import functional as F


def patches(values, layout):
    kh, kw = layout["kernel"]
    return (
        values.unfold(2, kh, layout["stride"])
        .unfold(3, kw, layout["stride"])
        .flatten(-2)
    )


class QuantizedPool(nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.log_alpha = (
            nn.Parameter(torch.tensor(1.5)) if layout["pool"] == "mean" else None
        )

    def output_scale(self, input_scale):
        return (
            input_scale
            if self.log_alpha is None
            else F.softplus(self.log_alpha) / (2 ** self.layout["output_bits"] - 1)
        )

    def threshold_table(self, input_scale):
        if self.log_alpha is None:
            return torch.zeros(0, dtype=torch.int64)
        n = self.layout["inputs"]
        boundary = (
            torch.arange(2 ** self.layout["output_bits"] - 1, dtype=torch.float64) + 0.5
        ) * self.output_scale(input_scale).detach().double()
        return (
            (torch.ceil(boundary * n / input_scale.detach().double()) - 1)
            .clamp(-1, n * (2 ** self.layout["input_bits"] - 1))
            .long()
        )

    @torch.no_grad()
    def calibrate(self, values, input_scale):
        if self.log_alpha is not None:
            real = patches(values, self.layout).mean(-1) * input_scale
            alpha = torch.quantile(real.flatten(), 0.995).clamp(0.25, 8)
            self.log_alpha.copy_(torch.log(torch.expm1(alpha)))

    def forward(self, values, input_scale, config=None, amount=1.0, mode="ste"):
        if self.log_alpha is None:
            return F.max_pool2d(
                values, self.layout["kernel"], self.layout["stride"]
            ), input_scale
        x = patches(values, self.layout)
        out_scale = self.output_scale(input_scale)
        soft = (x.mean(-1) * input_scale / out_scale).clamp(
            0, 2 ** self.layout["output_bits"] - 1
        )
        if mode == "exact" or amount >= 1:
            raw = x.detach().long().sum(-1)
            hard = torch.searchsorted(
                self.threshold_table(input_scale), raw.contiguous(), right=False
            ).float()
            out = hard if mode == "exact" else hard + (soft - soft.detach())
        else:
            out = soft + amount * (torch.floor(soft.detach() + 0.5) - soft).detach()
        return out, out_scale


class CompiledPool(nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.register_buffer(
            "thresholds",
            torch.zeros(
                0 if layout["pool"] == "max" else 2 ** layout["output_bits"] - 1,
                dtype=torch.int64,
            ),
        )

    def forward(self, values):
        x = patches(values.long(), self.layout)
        if self.layout["pool"] == "max":
            return x.amax(-1)
        return torch.searchsorted(self.thresholds, x.sum(-1).contiguous(), right=False)

    def affine_proxy(self):
        from .model import CompiledAffine

        d = self.layout
        physical = {**d, "kernel": None, "outputs": 1}
        affine = CompiledAffine(physical)
        n = d["inputs"]
        weight = (
            2 ** (torch.arange(n) * d["input_bits"])
            if d["pool"] == "max"
            else torch.ones(n, dtype=torch.int64)
        )
        # Radix max-pool coefficients can exceed int16; the physical binary
        # engine accepts int64. Avoid truncating them through the affine buffer.
        affine.weight = weight[None, :]
        if d["pool"] == "mean":
            affine.thresholds.copy_(self.thresholds[None, :])
        return affine

    def binary_engine(self):
        return self.affine_proxy().binary_engine()

    def engine_forward(self, values):
        x = patches(values.long(), self.layout)
        shape = x.shape[:-1]
        x = x.reshape(-1, self.layout["inputs"])
        bits = self.layout["input_bits"]
        binary = ((x[:, :, None] >> torch.arange(bits)) & 1).flatten(1)
        dual = (
            torch.stack((binary, 1 - binary), -1).flatten(1)
            if self.layout.get("dual_rails", True)
            else binary
        )
        w, bias, negative, lanes = self.binary_engine()
        raw = F.linear(dual, w, bias)
        if self.layout.get("positive_padding"):
            raw = raw[:, ::2]
        assert torch.equal(raw, raw[:, :1].expand_as(raw))
        raw = raw[:, 0] - negative[0]
        if self.layout["pool"] == "max":
            decoded = (raw[:, None] >> (torch.arange(self.layout["inputs"]) * bits)) & (
                2**bits - 1
            )
            return decoded.amax(1).reshape(shape)
        return torch.searchsorted(
            self.thresholds, raw.contiguous(), right=False
        ).reshape(shape)

    def physicality(self):
        n = self.layout["inputs"]
        bits = self.layout["input_bits"]
        magnitude = (
            2 ** (bits * n) - 1 if self.layout["pool"] == "max" else n * (2**bits - 1)
        )
        largest = (
            2 ** (bits * n - 1) if self.layout["pool"] == "max" else 2 ** (bits - 1)
        )
        start = magnitude + 15 * n * bits
        return {
            "valid": start <= 2**31 - 1 and largest + 15 <= 2**31 - 1,
            "maximum_raw_sum": magnitude,
            "maximum_starting_signal": start,
            "maximum_bookshelf_constant": largest + 15,
        }
