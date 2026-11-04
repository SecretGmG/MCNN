"""Deterministic 3 -> 4 -> 4 -> 3 logic and saturation reference."""

import torch

from .network import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig


@torch.no_grad()
def build_debug_network() -> BinaryNetwork:
    network = BinaryNetwork(
        BinaryNetworkConfig(
            input_size=3,
            input_max=1,
            bias_min=-15,
            layers=(
                BinaryLayerConfig(4),
                BinaryLayerConfig(4),
                BinaryLayerConfig(3, activation="bounded_integer"),
            ),
        )
    )
    rows = (
        # Hidden signals: x, y, x AND y, distractor.
        ([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]], [0, 0, -1, 0]),
        # XOR, AND, OR, NOR. Strict comparison at zero matters for every gate.
        ([[1, 1, -2, 0], [0, 0, 1, 0], [1, 1, 0, 0], [-1, -1, 0, 0]], [0, 0, 0, 1]),
        # Logic code, upper saturation, lower saturation and signed weights.
        ([[8, 4, 2, 1], [15, 15, 15, 0], [-15, 0, 0, 15]], [0, 0, 2]),
    )
    for layer, (weights, bias) in zip(network.layers, rows, strict=True):
        layer.weight.copy_(torch.tensor(weights))
        layer.bias.copy_(torch.tensor(bias))
    return network.project_().eval()
