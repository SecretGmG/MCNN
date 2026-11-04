"""Small training helpers shared by task-specific command line tools."""

from __future__ import annotations

import math

import torch

from .minecraft_network import MinecraftNetwork


def set_quantization_schedule(
    network: MinecraftNetwork,
    progress: float,
    *,
    start: float = 0.15,
    finish: float = 0.8,
    hot_temperature: float = 2.5,
    cold_temperature: float = 0.35,
) -> float:
    """Anneal continuous weights and sigmoid thresholds into exact hardware."""
    amount = min(1.0, max(0.0, (progress - start) / (finish - start)))
    amount = amount * amount * (3.0 - 2.0 * amount)
    temperature = math.exp(
        math.log(hot_temperature) * (1.0 - amount)
        + math.log(cold_temperature) * amount
    )
    for layer in network.layers:
        layer.quantization_progress = amount
        layer.surrogate_temperature = temperature
    return amount


@torch.no_grad()
def clamp_network_(network: MinecraftNetwork) -> None:
    for layer in network.layers:
        layer.clamp_parameters_()

