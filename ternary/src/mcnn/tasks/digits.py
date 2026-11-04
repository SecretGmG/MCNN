"""Twelve-by-twelve binary handwritten digit classification."""

from __future__ import annotations

import torch

from ..minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)


GRID_SIZE = 12
INPUT_SIZE = GRID_SIZE * GRID_SIZE
CLASS_COUNT = 10


def build_digit_network() -> MinecraftNetwork:
    """Build a four-minute dense classifier with one 4-level hidden layer."""
    return MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=INPUT_SIZE,
            input_max=1,
            initial_weight_std=0.9,
            surrogate_temperature=2.0,
            layers=(
                MinecraftLayerConfig(INPUT_SIZE, INPUT_SIZE + 1, activation_steps=3),
                MinecraftLayerConfig(
                    INPUT_SIZE,
                    INPUT_SIZE + 1,
                    activation_steps=15,
                    active_output_size=CLASS_COUNT,
                ),
            ),
        )
    )


@torch.no_grad()
def digit_predictions(network: MinecraftNetwork, inputs: torch.Tensor) -> torch.Tensor:
    return network(inputs, mode="exact")[:, :CLASS_COUNT]
