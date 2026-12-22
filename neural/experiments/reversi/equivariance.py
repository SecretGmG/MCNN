"""Tie a shallow binary board network to exact D4 rotation/reflection symmetry."""

from __future__ import annotations

import numpy as np
import torch


class D4Projection:
    """One orbit of eight threshold units per learned base feature.

    The exported model is an ordinary dense binary graph: tying changes only
    its weights, not its circuitry, inputs, inference count or runtime.
    """

    def __init__(self, model, size):
        if len(model.layers) != 2 or model.carry_width or model.layout.widths[1] % 8:
            raise ValueError(
                "D4 tying needs one hidden layer, no carry, and width divisible by eight"
            )
        self.model = model
        area = size * size
        grid = np.arange(area).reshape(size, size)
        maps = np.stack(
            [
                np.rot90(np.fliplr(grid) if f else grid, r).ravel()
                for f in (0, 1)
                for r in range(4)
            ]
        )
        inputs = np.concatenate((maps, maps + area), axis=1)
        self.inputs = torch.tensor(inputs)
        self.inverse = torch.tensor(np.argsort(inputs, axis=1))
        width = model.layout.widths[1]
        hidden = []
        for h in range(8):
            perm = []
            for g in range(8):
                composition = inputs[g][np.argsort(inputs[h])]
                k = next(k for k in range(8) if np.array_equal(inputs[k], composition))
                perm.append(k)
            hidden.append((8 * np.arange(width // 8)[:, None] + np.array(perm)).ravel())
        self.hidden = torch.tensor(np.stack(hidden))
        outputs = model.layout.widths[-1]
        self.outputs = torch.tensor(
            np.concatenate((maps, np.tile(np.arange(area, outputs), (8, 1))), axis=1)
        )

    @torch.no_grad()
    def project(self, *, grad=False):
        first, last = self.model.layers
        weights = first.weight.grad if grad else first.weight
        bias = first.bias.grad if grad else first.bias
        if weights is None or bias is None:
            return
        canonical = weights[:, first.order.argsort()].reshape(-1, 8, weights.shape[1])
        base = torch.stack([canonical[:, g, self.inverse[g]] for g in range(8)]).mean(0)
        tied = torch.stack(
            [base[:, self.inputs[g]] for g in range(8)], dim=1
        ).reshape_as(weights)
        weights.copy_(tied[:, first.order])
        bias.copy_(
            bias.reshape(-1, 8).mean(1, keepdim=True).expand(-1, 8).reshape_as(bias)
        )
        weights = last.weight.grad if grad else last.weight
        bias = last.bias.grad if grad else last.bias
        if weights is None or bias is None:
            return
        canonical = weights[:, last.order.argsort()]
        tied = torch.stack(
            [canonical[self.outputs[g]][:, self.hidden[g]] for g in range(8)]
        ).mean(0)
        weights.copy_(tied[:, last.order])
        bias.copy_(torch.stack([bias[self.outputs[g]] for g in range(8)]).mean(0))
