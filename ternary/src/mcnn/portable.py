"""Compact JSON export shared by the local browser application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .minecraft_network import MinecraftNetwork


@torch.no_grad()
def portable_model(
    network: MinecraftNetwork,
    *,
    task: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Export exact integer inference without hardware scheduling details."""
    network = network.eval()
    return {
        "format": "mcnn.portable.v1",
        "task": task,
        "input_size": network.config.input_size,
        "metadata": metadata,
        "layers": [
            {
                "weights": layer.discrete_weight().to(torch.int8).tolist(),
                "thresholds": layer.ordered_threshold(rounded=True)
                .to(torch.int16)
                .tolist(),
            }
            for layer in network.layers
        ],
    }


def save_portable_model(model: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model, separators=(",", ":")), encoding="ascii")
    return output
