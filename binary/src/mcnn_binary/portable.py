"""Readable discrete export and independent Python integer inference."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .network import BinaryNetwork, BinaryNetworkConfig, weight_bounds

FORMAT = "mcnn.binary.portable.v1"


def portable_model(network: BinaryNetwork) -> dict:
    return {
        "format": FORMAT,
        "config": network.config.to_dict(),
        "layers": [
            {
                "weights": layer.discrete_weight()
                .detach()
                .to(device="cpu", dtype=torch.int64)
                .tolist(),
                "bias": layer.discrete_bias()
                .detach()
                .to(device="cpu", dtype=torch.int64)
                .tolist(),
            }
            for layer in network.layers
        ],
    }


def validate(model: dict) -> BinaryNetworkConfig:
    if model.get("format") != FORMAT:
        raise ValueError("unsupported portable binary format")
    config = BinaryNetworkConfig.from_dict(model["config"])
    if len(model["layers"]) != len(config.layers):
        raise ValueError("layer count does not match config")
    size = config.input_size
    for row, layer in zip(model["layers"], config.layers, strict=True):
        weights, bias = row["weights"], row["bias"]
        if len(weights) != layer.output_size or len(bias) != layer.output_size:
            raise ValueError("invalid output dimensions")
        if any(len(w) != size for w in weights):
            raise ValueError("invalid input dimensions")
        for output, weights_row in enumerate(weights):
            low, high = weight_bounds(config, output)
            if any(type(w) is not int or not low <= w <= high for w in weights_row):
                raise ValueError("invalid integer weights")
        if any(type(b) is not int or b < config.bias_min for b in bias):
            raise ValueError("invalid integer biases")
        size = layer.output_size
    return config


def infer(model: dict, inputs: list[int]) -> list[int]:
    config = validate(model)
    if len(inputs) != config.input_size or any(
        type(x) is not int or not 0 <= x <= config.input_max for x in inputs
    ):
        raise ValueError("invalid integer inputs")
    values = inputs
    for row, layer in zip(model["layers"], config.layers, strict=True):
        sums = [
            sum(w * x for w, x in zip(weights, values, strict=True)) + bias
            for weights, bias in zip(row["weights"], row["bias"], strict=True)
        ]
        if layer.activation == "binary_step":
            values = [int(x > 0) for x in sums]
        else:
            values = [min(layer.output_max, max(layer.output_min, x)) for x in sums]
    return values


def save_portable_model(network: BinaryNetwork, path: str | Path) -> Path:
    model = portable_model(network)
    validate(model)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    return output


def load_portable_model(path: str | Path) -> dict:
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(model)
    return model
