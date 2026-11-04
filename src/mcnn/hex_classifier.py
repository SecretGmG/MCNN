"""Exact 4x4 hexadecimal classifier for the streamed Minecraft network."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from .minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
    physical_order_logical_indices,
)
from .ram import StackedRamProgram, compile_network_stacked_ram


HEX_LABELS = "0123456789ABCDEF"
DISPLAY_SIDE = 4
DISPLAY_SIZE = DISPLAY_SIDE**2
PIXEL_OFF = 0
PIXEL_ON = 15

# Glyphs are authored exactly as they appear on the physical 4x4 screen.
HEX_GLYPHS: tuple[tuple[str, ...], ...] = (
    ("1111", "1001", "1001", "1111"),
    ("0010", "0110", "0010", "0111"),
    ("1110", "0010", "0100", "1111"),
    ("1110", "0011", "0001", "1110"),
    ("1010", "1010", "1111", "0010"),
    ("1111", "1000", "0111", "0001"),
    ("0111", "1000", "1111", "1001"),
    ("1111", "0001", "0010", "0100"),
    ("0110", "1001", "1111", "0110"),
    ("1111", "1001", "1111", "0001"),
    ("0110", "1001", "1111", "1001"),
    ("1110", "1001", "1110", "1110"),
    ("0111", "1000", "1000", "0111"),
    ("1100", "1010", "1010", "1100"),
    ("1111", "1000", "1110", "1111"),
    ("1111", "1000", "1110", "1000"),
)


def glyph_bits() -> Tensor:
    """Return the 16 canonical glyphs in physical row-major order."""
    return torch.tensor(
        [
            [int(pixel) for row in glyph for pixel in row]
            for glyph in HEX_GLYPHS
        ],
        dtype=torch.float32,
    )


def physical_to_logical(values: Tensor) -> Tensor:
    """Permute physical row-major values into logical circulation order."""
    if values.shape[-1] != DISPLAY_SIZE:
        raise ValueError(f"expected a final dimension of {DISPLAY_SIZE}")
    order = physical_order_logical_indices(DISPLAY_SIZE).to(values.device)
    logical = torch.empty_like(values)
    logical[..., order] = values
    return logical


def logical_to_physical(values: Tensor) -> Tensor:
    """Permute logical circulation values onto the physical row-major screen."""
    if values.shape[-1] != DISPLAY_SIZE:
        raise ValueError(f"expected a final dimension of {DISPLAY_SIZE}")
    order = physical_order_logical_indices(DISPLAY_SIZE).to(values.device)
    return values[..., order]


@torch.no_grad()
def build_hex_classifier() -> MinecraftNetwork:
    """Build the exact nearest-template classifier.

    Each output is ``clamp(HammingMatches(input, glyph) - 1, 0, 15)``.
    Pixels use redstone levels 0 and 15. The class with the largest output is
    therefore the glyph with the smallest Hamming distance.
    """
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=DISPLAY_SIZE,
            input_max=PIXEL_ON,
            layers=(
                MinecraftLayerConfig(
                    output_size=DISPLAY_SIZE,
                    weight_cycles=DISPLAY_SIZE + 1,
                    activation_steps=15,
                ),
            ),
        )
    )
    layer = network.layers[0]
    templates = glyph_bits()
    physical_weights = torch.where(templates > 0, 1.0, -1.0)
    output_order = physical_order_logical_indices(DISPLAY_SIZE)

    layer.weight.zero_()
    layer.bias.zero_()
    for physical_output, logical_output in enumerate(output_order.tolist()):
        layer.weight[logical_output] = physical_to_logical(
            physical_weights[physical_output]
        )
        zero_pixels = int((templates[physical_output] == 0).sum().item())
        layer.bias[logical_output] = PIXEL_ON * (1 - zero_pixels)
    layer.threshold.copy_(
        (PIXEL_ON * torch.arange(1, 15, dtype=torch.float32)).expand(
            DISPLAY_SIZE, -1
        )
    )
    return network.project_().eval()


def expected_physical_scores(physical_inputs: Tensor) -> Tensor:
    """Return exact Hamming scores for physical 0/15 input vectors."""
    if physical_inputs.ndim != 2 or physical_inputs.shape[1] != DISPLAY_SIZE:
        raise ValueError(f"expected [batch, {DISPLAY_SIZE}] inputs")
    if bool(((physical_inputs != PIXEL_OFF) & (physical_inputs != PIXEL_ON)).any()):
        raise ValueError("classifier inputs must contain only 0 or 15")
    bits = physical_inputs / PIXEL_ON
    templates = glyph_bits().to(physical_inputs.device)
    matches = (bits[:, None, :] == templates[None, :, :]).sum(-1)
    return (matches - 1).clamp(0, 15).to(physical_inputs.dtype)


@torch.no_grad()
def classify_physical(network: MinecraftNetwork, physical_inputs: Tensor) -> Tensor:
    """Evaluate physical row-major inputs and return row-major class scores."""
    logical_inputs = physical_to_logical(physical_inputs)
    return logical_to_physical(network(logical_inputs, mode="exact"))


def hex_classifier_program() -> StackedRamProgram:
    return compile_network_stacked_ram(build_hex_classifier())


@torch.no_grad()
def verify_hex_classifier(network: MinecraftNetwork) -> dict[str, object]:
    """Exhaustively verify all 65,536 binary 4x4 images."""
    codes = torch.arange(1 << DISPLAY_SIZE, dtype=torch.int64)
    shifts = torch.arange(DISPLAY_SIZE - 1, -1, -1, dtype=torch.int64)
    inputs = ((codes[:, None] >> shifts) & 1).to(torch.float32) * PIXEL_ON
    actual = classify_physical(network, inputs)
    expected = expected_physical_scores(inputs)
    difference = (actual - expected).abs()
    templates = glyph_bits()
    distances = (templates[:, None, :] != templates[None, :, :]).sum(-1)
    distances.fill_diagonal_(DISPLAY_SIZE + 1)
    nearest = torch.nonzero(distances == distances.min(), as_tuple=False)[0]
    canonical = templates * PIXEL_ON
    canonical_scores = classify_physical(network, canonical)
    return {
        "binary_inputs_checked": int(inputs.shape[0]),
        "class_scores_checked": int(actual.numel()),
        "maximum_absolute_error": int(difference.max().item()),
        "all_scores_exact": bool(torch.equal(actual, expected)),
        "canonical_predictions": [
            HEX_LABELS[index]
            for index in canonical_scores.argmax(dim=1).tolist()
        ],
        "canonical_accuracy": float(
            (
                canonical_scores.argmax(dim=1)
                == torch.arange(DISPLAY_SIZE)
            )
            .to(torch.float32)
            .mean()
            .item()
        ),
        "minimum_template_hamming_distance": int(distances.min().item()),
        "closest_template_pair": [
            HEX_LABELS[int(nearest[0])], HEX_LABELS[int(nearest[1])]
        ],
    }


def _test_vector(
    network: MinecraftNetwork, name: str, pixels: Sequence[int]
) -> dict[str, object]:
    physical = torch.tensor([pixels], dtype=torch.float32)
    scores = classify_physical(network, physical)[0].to(torch.int64)
    return {
        "name": name,
        "physical_input": [int(value) for value in pixels],
        "physical_rows": [
            [int(value) for value in pixels[start : start + DISPLAY_SIDE]]
            for start in range(0, DISPLAY_SIZE, DISPLAY_SIDE)
        ],
        "physical_scores_0_to_f": scores.tolist(),
        "prediction": HEX_LABELS[int(scores.argmax().item())],
    }


def hex_classifier_manifest(
    network: MinecraftNetwork,
    program: StackedRamProgram,
    verification: dict[str, object],
) -> dict[str, object]:
    templates = glyph_bits().to(torch.int64)
    timing = network.timing(include_output_handoff=True)
    canonical_inputs = templates * PIXEL_ON
    return {
        "name": "4x4 hexadecimal nearest-template classifier",
        "description": (
            "One dense streamed layer emits 16 scores in physical row-major "
            "0-F order. The largest score is the predicted hexadecimal glyph."
        ),
        "input": {
            "shape": [DISPLAY_SIDE, DISPLAY_SIDE],
            "physical_order": "row-major: [0,1,2,3], [4,5,6,7], ...",
            "off": PIXEL_OFF,
            "on": PIXEL_ON,
        },
        "output": {
            "shape": [DISPLAY_SIDE, DISPLAY_SIDE],
            "physical_order": "row-major scores for 0,1,...,F",
            "score": "clamp(Hamming matches - 1, 0, 15)",
            "decision": "select any output with maximum signal strength",
        },
        "glyphs": {
            label: list(rows) for label, rows in zip(HEX_LABELS, HEX_GLYPHS, strict=True)
        },
        "physical_to_logical_indices": physical_order_logical_indices(
            DISPLAY_SIZE
        ).tolist(),
        "network_config": network.config.to_dict(),
        "physicality": network.physicality(),
        "timing": timing,
        "verification": verification,
        "test_vectors": [
            _test_vector(network, f"canonical_{label}", pixels.tolist())
            for label, pixels in zip(HEX_LABELS, canonical_inputs, strict=True)
        ],
        "ram": program.to_dict(),
    }
