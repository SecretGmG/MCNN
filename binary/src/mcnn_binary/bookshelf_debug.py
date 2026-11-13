"""Dense 3 -> 10 -> 4 reference probing i32 constants and +/-1 cancellation."""

import torch
from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL

from .network import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig

OUTPUT_NAMES = ("logic_code", "seven", "one", "zero")


@torch.no_grad()
def build_bookshelf_debug_network() -> BinaryNetwork:
    maximum = MAX_BOOKSHELF_SIGNAL
    network = BinaryNetwork(
        BinaryNetworkConfig(
            input_size=3,
            input_max=1,
            weight_mode="bookshelf",
            bias_min=-maximum,
            layers=(
                BinaryLayerConfig(10),
                BinaryLayerConfig(4, activation="bounded_integer"),
            ),
        )
    )
    first, final = network.layers
    # Paired polarities implement x AND NOT y, and NOT x AND y, at two
    # magnitudes: the maximum encodable strength and the float32 precision edge.
    for group, magnitude in enumerate((maximum - 15, (1 << 24) + 1)):
        start = 4 * group
        first.weight[start : start + 4].copy_(
            torch.tensor(
                [
                    [magnitude, -15, 1],
                    [15, -magnitude, -1],
                    [-15, magnitude, 1],
                    [-magnitude, 15, -1],
                ],
                dtype=torch.float64,
            )
        )
        first.bias[start : start + 4].copy_(
            torch.tensor(
                [
                    -magnitude + 1,
                    0,
                    -magnitude + 1,
                    0,
                ],
                dtype=torch.float64,
            )
        )
    # Two constant true outputs make the final stage test large cancellations.
    first.weight[8:].fill_(1)
    first.bias[8:].fill_(1)
    final.weight.zero_()
    final.bias.zero_()
    final.weight[0].copy_(torch.tensor([1, 1, 2, 2, 1, 1, 2, 2, 1, -1]))
    # The odd-row bias is exactly M after compensation, while its result is 7.
    magnitude = maximum - 22
    final.weight[1, 8] = -magnitude
    final.bias[1] = magnitude + 7
    # Subtract almost M to get exactly one, including a zero-strength module.
    magnitude = maximum - 15
    final.weight[2, 8] = magnitude
    final.weight[2, 9] = -15
    final.bias[2] = -magnitude + 16
    # Opposite-polarity cancellation at the strict-zero boundary.
    final.weight[3, 8] = -magnitude
    final.bias[3] = magnitude
    return network.project_().eval()
