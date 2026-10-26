"""Optimization helpers for exact single-pass game policies."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from .minecraft_network import MinecraftNetwork


class NetworkBackedModel(Protocol):
    network: MinecraftNetwork


def configure_annealing(
    model: NetworkBackedModel,
    epoch: int,
    relaxed_epochs: int,
    exact_epochs: int,
) -> tuple[float, float]:
    total = relaxed_epochs + exact_epochs
    progress = epoch / max(1, total)
    temperature = 3.0 * (0.65 / 3.0) ** progress
    if epoch < relaxed_epochs:
        quantization = 0.0
    else:
        phase = (epoch - relaxed_epochs) / max(1, exact_epochs)
        quantization = 0.5 - 0.5 * np.cos(np.pi * min(1.0, phase))
    for layer in model.network.layers:
        layer.surrogate_temperature = temperature
        layer.quantization_progress = quantization
    return temperature, quantization


def quantization_loss(model: NetworkBackedModel) -> Tensor:
    terms = []
    for layer in model.network.layers:
        weight = layer.weight.clamp(-1, 1)
        terms.append((weight - weight.round()).square().mean())
        terms.append(0.1 * (layer.threshold - layer.threshold.round()).square().mean())
    return torch.stack(terms).mean()


def policy_loss(
    logits: Tensor,
    values: Tensor,
    legal: Tensor,
    *,
    target_temperature: float,
) -> Tensor:
    masked_values = values.masked_fill(~legal, -torch.inf)
    target = torch.softmax(masked_values / target_temperature, dim=1)
    masked_logits = logits.masked_fill(~legal, -torch.inf)
    log_probabilities = torch.log_softmax(masked_logits, dim=1).masked_fill(~legal, 0.0)
    return -(target * log_probabilities).sum(dim=1).mean()


def clamp_physical_parameters(model: NetworkBackedModel) -> None:
    with torch.no_grad():
        for layer in model.network.layers:
            layer.weight.clamp_(-1.25, 1.25)
            layer.threshold.clamp_(
                -model.network.config.accumulator_limit,
                model.network.config.accumulator_limit,
            )
