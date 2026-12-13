"""Typed, portable sequential networks shared by both hardware engines.

Arithmetic and activation are separate modules. Logical compatibility is checked
at construction; hardware conversion boundaries are reported by the exporter.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import torch


@dataclass(frozen=True)
class Signal:
    width: int
    maximum: int | None = 1
    encoding: str = "binary"

    def __post_init__(self):
        if (
            type(self.width) is not int
            or self.width < 1
            or (
                self.maximum is not None
                and (type(self.maximum) is not int or self.maximum < 1)
            )
        ):
            raise ValueError("invalid signal dimensions/range")
        if self.encoding not in ("binary", "raw", "count", "hex"):
            raise ValueError("unknown signal encoding")
        if (self.encoding == "raw") != (self.maximum is None):
            raise ValueError("only raw sums have an unspecified range")
        if self.encoding == "hex" and self.maximum > 15:
            raise ValueError("hex signals must fit 0..15")
        if self.encoding == "binary" and self.maximum != 1:
            raise ValueError("binary signals must have range 0..1")


@dataclass(frozen=True)
class BinaryAffine:
    name: str
    weights: tuple[tuple[int, ...], ...]
    bias: tuple[int, ...]

    def __post_init__(self):
        if (
            not self.weights
            or not self.weights[0]
            or len(self.weights) != len(self.bias)
            or any(len(r) != len(self.weights[0]) for r in self.weights)
        ):
            raise ValueError("invalid affine dimensions")
        if any(type(v) is not int for r in self.weights for v in r) or any(
            type(v) is not int for v in self.bias
        ):
            raise ValueError("binary affine parameters must be integers")

    def output(self, signal):
        if signal.maximum != 1:
            raise ValueError(
                f"{self.name}: binary engine requires binary inputs (0..1), received {signal.encoding} range 0..{signal.maximum}; add an explicit EncodeBits module or use a ternary engine"
            )
        if signal.width != len(self.weights[0]):
            raise ValueError(f"{self.name}: binary input width mismatch")
        return Signal(len(self.weights), None, "raw")

    def evaluate(self, values):
        return [
            sum(w * x for w, x in zip(row, values, strict=True)) + b
            for row, b in zip(self.weights, self.bias, strict=True)
        ]

    def to_dict(self):
        return {"kind": "binary_affine", **asdict(self)}


@dataclass(frozen=True)
class MonotonicActivation:
    """General monotonic integer activation: count strictly exceeded thresholds."""

    name: str
    thresholds: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if (
            not self.thresholds
            or len(self.thresholds[0]) < 1
            or any(len(r) != len(self.thresholds[0]) for r in self.thresholds)
        ):
            raise ValueError(
                "activation needs a nonempty threshold row for every output"
            )
        if any(type(t) is not int for row in self.thresholds for t in row) or any(
            b < a for row in self.thresholds for a, b in pairwise(row)
        ):
            raise ValueError("activation thresholds must be ordered integers")

    def output(self, signal):
        if signal.encoding != "raw" or signal.width != len(self.thresholds):
            raise ValueError(
                f"{self.name}: threshold activation requires matching raw affine sums"
            )
        return Signal(signal.width, len(self.thresholds[0]), "count")

    def evaluate(self, values):
        return [
            sum(v > t for t in row)
            for v, row in zip(values, self.thresholds, strict=True)
        ]

    def to_dict(self):
        return {"kind": "monotonic_activation", **asdict(self)}


# Compatibility for existing callers; new networks use the monotonic name.
ThresholdActivation = MonotonicActivation


@dataclass(frozen=True)
class EncodeBits:
    name: str
    bits: int
    complements: bool = False

    def __post_init__(self):
        if (
            type(self.bits) is not int
            or not 1 <= self.bits <= 4
            or type(self.complements) is not bool
        ):
            raise ValueError("invalid bit encoder")

    def output(self, signal):
        if signal.maximum is None or signal.maximum >= 2**self.bits:
            raise ValueError(f"{self.name}: value does not fit explicit bit encoder")
        return Signal(signal.width * self.bits * (2 if self.complements else 1))

    def evaluate(self, values):
        result = []
        for value in values:
            for bit in range(self.bits):
                v = (value >> bit) & 1
                result.append(v)
                if self.complements:
                    result.append(1 - v)
        return result

    def to_dict(self):
        return {"kind": "encode_bits", **asdict(self)}


@dataclass(frozen=True)
class Ternary:
    name: str
    network: object

    def output(self, signal):
        cfg = self.network.config
        if signal.maximum is None or signal.maximum > cfg.input_max:
            raise ValueError(
                f"{self.name}: ternary input range exceeds 0..{cfg.input_max}"
            )
        if signal.width != cfg.input_size:
            raise ValueError(f"{self.name}: ternary input width mismatch")
        if not self.network.physicality()["within_accumulator_limit"]:
            raise ValueError(f"{self.name}: unsafe ternary operands or accumulator")
        return Signal(
            cfg.layers[-1].output_size, cfg.layers[-1].activation_steps, "hex"
        )

    def evaluate(self, values):
        with torch.no_grad():
            return (
                self.network(torch.tensor([values], dtype=torch.float32), mode="exact")[
                    0
                ]
                .long()
                .tolist()
            )

    def to_dict(self):
        return {
            "kind": "ternary",
            "name": self.name,
            "config": self.network.config.to_dict(),
            "layers": [
                {
                    "weights": l.discrete_weight().long().tolist(),
                    "bias": l.encoded_bias(rounded=True).long().tolist(),
                    "thresholds": l.ordered_post_bias_thresholds(rounded=True)
                    .long()
                    .tolist(),
                }
                for l in self.network.layers
            ],
        }


class Network:
    format = "mcnn.network.v1"

    def __init__(self, input_signal: Signal, modules=(), name="network", metadata=None):
        self.metadata = dict(metadata or {})
        self.input = input_signal
        self.name = name
        self.modules = []
        self.signals = [input_signal]
        for module in modules:
            self.add(module)

    def add(self, module):
        if not module.name or any(m.name == module.name for m in self.modules):
            raise ValueError("module names must be nonempty and unique")
        output = module.output(self.signals[-1])
        self.modules.append(module)
        self.signals.append(output)
        return self

    def evaluate(self, values):
        if len(values) != self.input.width or any(
            type(v) is not int
            or (v < 0 and self.input.encoding != "raw")
            or (self.input.maximum is not None and v > self.input.maximum)
            for v in values
        ):
            raise ValueError("invalid network input values")
        for module in self.modules:
            values = module.evaluate(values)
        return values

    def to_dict(self):
        return {
            "format": self.format,
            "name": self.name,
            "metadata": self.metadata,
            "input": asdict(self.input),
            "modules": [m.to_dict() for m in self.modules],
        }

    def _json(self):
        return json.dumps(self.to_dict(), indent=2) + "\n"

    def fingerprint(self):
        """Digest of the checkpoint as written by save(), before hardware lowering."""
        return sha256(self._json().encode()).hexdigest()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self._json())
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, data):
        if data["format"] != cls.format:
            raise ValueError("unsupported network format")
        result = cls(
            Signal(**data["input"]),
            name=data["name"],
            metadata=data.get("metadata", {}),
        )
        for entry in data["modules"]:
            d = dict(entry)
            kind = d.pop("kind")
            if kind == "binary_affine":
                d["weights"] = tuple(map(tuple, d["weights"]))
                d["bias"] = tuple(d["bias"])
                module = BinaryAffine(**d)
            elif kind in ("monotonic_activation", "threshold_activation"):
                d["thresholds"] = tuple(map(tuple, d["thresholds"]))
                module = MonotonicActivation(**d)
            elif kind == "encode_bits":
                module = EncodeBits(**d)
            elif kind == "ternary":
                from mcnn.minecraft_network import (
                    MinecraftNetwork,
                    MinecraftNetworkConfig,
                )

                native = MinecraftNetwork(MinecraftNetworkConfig.from_dict(d["config"]))
                with torch.no_grad():
                    for target, row in zip(native.layers, d["layers"], strict=True):
                        target.weight.copy_(torch.tensor(row["weights"]))
                        target.bias.copy_(torch.tensor(row["bias"]))
                        target.threshold.copy_(
                            torch.tensor(row["thresholds"]).reshape_as(target.threshold)
                        )
                module = Ternary(d["name"], native)
            else:
                raise ValueError(f"unknown module kind {kind}")
            result.add(module)
        return result

    def add_binary(self, network, name="binary"):
        if network.config.input_max != 1:
            raise ValueError(f"{name}: binary hardware requires input_max=1")
        for i, layer in enumerate(network.layers):
            self.add(
                BinaryAffine(
                    f"{name}.{i}.affine",
                    tuple(map(tuple, layer.discrete_weight().long().tolist())),
                    tuple(layer.discrete_bias().long().tolist()),
                )
            )
            cfg = layer.config
            if cfg.activation == "binary_step":
                thresholds = ((0,),) * cfg.output_size
            elif cfg.output_min == 0 and 1 <= cfg.output_max <= 15:
                thresholds = (tuple(range(cfg.output_max)),) * cfg.output_size
            else:
                raise ValueError(
                    "binary builder supports steps or integer bounds 0..15"
                )
            self.add(MonotonicActivation(f"{name}.{i}.activation", thresholds))
        return self
