"""Learned per-feature threshold curves on unclipped signed integer sums."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .components import WindowNetwork


class LearnedThresholdActivation(nn.Module):
    """q ordered signed thresholds produce levels 0..q; no input clipping.

    Uniform thresholds 0..q-1 recover the old clamp on integer inputs. Threshold
    gaps/offsets are learned separately per feature and shared over positions.
    """

    def __init__(self, features, output_max=15, temperature=1.0):
        super().__init__()
        if (
            type(features) is not int
            or features < 1
            or type(output_max) is not int
            or output_max < 1
        ):
            raise ValueError("features and output maximum must be positive integers")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        self.threshold = nn.Parameter(
            torch.arange(output_max, dtype=torch.float64).repeat(features, 1)
        )
        self.output_max = output_max
        self.temperature = temperature

    def ordered_thresholds(self, rounded=True):
        values = self.threshold.sort(dim=1).values
        return values.round() if rounded else values

    def forward(self, values, mode="exact"):
        if values.shape[-1] != self.threshold.shape[0] or mode not in (
            "exact",
            "ste",
            "relaxed",
        ):
            raise ValueError("invalid activation shape or mode")
        if not torch.isfinite(values).all():
            raise ValueError("activation sums must be finite")
        if mode != "relaxed" and not torch.equal(values, values.round()):
            raise ValueError("hard activation requires integer sums")
        if mode == "exact":
            return (
                (
                    values.to(torch.int64).unsqueeze(-1)
                    > self.ordered_thresholds().to(torch.int64)
                )
                .sum(-1)
                .double()
            )
        soft = torch.sigmoid(
            (values.double().unsqueeze(-1) - self.ordered_thresholds(False))
            / self.temperature
        ).sum(-1)
        if mode == "relaxed":
            return soft
        hard = (
            (
                values.detach().to(torch.int64).unsqueeze(-1)
                > self.ordered_thresholds().detach().to(torch.int64)
            )
            .sum(-1)
            .double()
        )
        return hard + (soft - soft.detach())

    @torch.no_grad()
    def calibrate_(self, values):
        values = values.reshape(-1, self.threshold.shape[0]).double()
        quantiles = torch.quantile(
            values,
            torch.linspace(0.05, 0.95, self.output_max, dtype=torch.float64),
            dim=0,
        ).T
        self.threshold.copy_(
            quantiles + torch.linspace(-0.2, 0.2, self.output_max, dtype=torch.float64)
        )
        self.constrain_()

    @torch.no_grad()
    def constrain_(self):
        self.threshold.clamp_(-(2**31 - 1), 2**31 - 1)

    def physicality(self):
        t = self.ordered_thresholds().detach()
        return {
            "valid": bool(
                torch.isfinite(t).all()
                and (t >= -(2**31 - 1)).all()
                and (t <= 2**31 - 1).all()
            ),
            "threshold_min": int(t.min()),
            "threshold_max": int(t.max()),
            "implementation": "user-assumed arbitrary per-output activation; no schematic export",
        }


class LearnedWindowNetwork(WindowNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activation = LearnedThresholdActivation(
            self.outputs, self.network.output_max
        )

    def raw_windows(self, images, mode="exact"):
        patches = F.unfold(
            images, kernel_size=self.kernel, stride=self.stride
        ).transpose(1, 2)
        return self.network.preactivation(patches.reshape(-1, patches.shape[-1]), mode)

    def forward(self, images, mode="exact"):
        encoded = self.activation(self.raw_windows(images, mode), mode)
        h, w = self.output_shape(*images.shape[-2:])
        return (
            encoded.reshape(len(images), h * w, self.outputs)
            .transpose(1, 2)
            .reshape(len(images), self.outputs, h, w)
        )
