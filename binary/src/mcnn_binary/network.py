"""Integer-weight layers with strict binary steps and bounded integer outputs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL
from torch import Tensor, nn
from torch.nn import functional as F

ForwardMode = Literal["exact", "ste", "relaxed"]
Activation = Literal["binary_step", "bounded_integer"]


def _integer(value: object, name: str) -> None:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")


@dataclass(frozen=True)
class BinaryLayerConfig:
    output_size: int
    activation: Activation = "binary_step"
    output_min: int = 0
    output_max: int = 15

    def __post_init__(self) -> None:
        for name in ("output_size", "output_min", "output_max"):
            _integer(getattr(self, name), name)
        if self.output_size <= 0:
            raise ValueError("output_size must be positive")
        if self.activation not in ("binary_step", "bounded_integer"):
            raise ValueError("unsupported activation")
        if self.output_min > self.output_max:
            raise ValueError("output_min must not exceed output_max")


@dataclass(frozen=True)
class BinaryNetworkConfig:
    input_size: int
    layers: tuple[BinaryLayerConfig, ...]
    input_max: int = 15
    weight_min: int = -15
    weight_max: int = 15
    bias_min: int = 1
    initial_weight_std: float = 0.5
    surrogate_temperature: float | None = None
    weight_mode: Literal["bounded", "bookshelf"] = "bounded"

    def __post_init__(self) -> None:
        for name in ("input_size", "input_max", "weight_min", "weight_max", "bias_min"):
            _integer(getattr(self, name), name)
        if self.input_size <= 0 or self.input_max <= 0:
            raise ValueError("input_size and input_max must be positive")
        if not self.layers or not all(
            isinstance(layer, BinaryLayerConfig) for layer in self.layers
        ):
            raise ValueError("layers must contain BinaryLayerConfig entries")
        if self.weight_mode not in ("bounded", "bookshelf"):
            raise ValueError("weight_mode must be bounded or bookshelf")
        if self.weight_min > self.weight_max:
            raise ValueError("weight_min must not exceed weight_max")
        if not math.isfinite(self.initial_weight_std) or self.initial_weight_std < 0:
            raise ValueError("initial_weight_std must be finite and nonnegative")
        if self.surrogate_temperature is not None and (
            not math.isfinite(self.surrogate_temperature)
            or self.surrogate_temperature <= 0
        ):
            raise ValueError("surrogate_temperature must be finite and positive")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["layers"] = [asdict(layer) for layer in self.layers]
        return result

    @classmethod
    def from_dict(cls, values: dict) -> BinaryNetworkConfig:
        data = dict(values)
        data["layers"] = tuple(BinaryLayerConfig(**layer) for layer in data["layers"])
        return cls(**data)


def weight_bounds(config: BinaryNetworkConfig, output: int) -> tuple[int, int]:
    """Physical i32 mode uses asymmetric bounds for alternating output rows."""
    if config.weight_mode == "bookshelf":
        return (
            (-15, MAX_BOOKSHELF_SIGNAL - 15)
            if output % 2 == 0
            else (15 - MAX_BOOKSHELF_SIGNAL, 15)
        )
    return config.weight_min, config.weight_max


def _ste(hard: Tensor, soft: Tensor) -> Tensor:
    # Addition of an exact zero keeps the forward value exactly discrete.
    return hard.detach() + (soft - soft.detach())


class BinaryLayer(nn.Module):
    def __init__(
        self,
        input_size: int,
        config: BinaryLayerConfig,
        *,
        network_config: BinaryNetworkConfig,
    ) -> None:
        super().__init__()
        self.config = config
        # Training-only optimization; checkpoints retain the canonical int64 backend.
        self.fast_integer_training = False
        self.network_config = network_config
        dtype = (
            torch.float64
            if network_config.weight_mode == "bookshelf"
            else torch.float32
        )
        self.weight = nn.Parameter(
            torch.empty(config.output_size, input_size, dtype=dtype)
        )
        self.bias = nn.Parameter(
            torch.full(
                (config.output_size,),
                float(max(1, network_config.bias_min)),
                dtype=dtype,
            )
        )
        nn.init.normal_(self.weight, std=network_config.initial_weight_std)

    def _check_precision(self) -> None:
        if self.network_config.weight_mode == "bookshelf" and (
            self.weight.dtype != torch.float64 or self.bias.dtype != torch.float64
        ):
            raise ValueError(
                "bookshelf weight mode requires float64 parameters; do not cast to float32"
            )

    def bounded_weight(self) -> Tensor:
        self._check_precision()
        bounds = [
            weight_bounds(self.network_config, row)
            for row in range(self.weight.shape[0])
        ]
        limits = torch.tensor(
            bounds, dtype=self.weight.dtype, device=self.weight.device
        )
        return self.weight.clamp(min=limits[:, :1], max=limits[:, 1:])

    def discrete_weight(self) -> Tensor:
        return self.bounded_weight().round()

    def discrete_bias(self) -> Tensor:
        self._check_precision()
        return self.bias.round().clamp_min(self.network_config.bias_min)

    def hard_linear(self, inputs, weight, bias, *, mode):
        """Canonical integer accumulation, optionally accelerated during STE only.

        Binary integer sums are also exact in IEEE float64 when the sum of
        absolute terms is <= 2**53. Under that conservative bound every product
        and intermediate partial sum is exactly representable. Otherwise fall
        back to int64. A 2**52 guard leaves a bit of margin in the bound
        calculation. Exact evaluation always uses the reference backend.
        """
        if self.fast_integer_training and mode == "ste":
            x = inputs.detach().to(torch.float64)
            w = weight.detach().to(torch.float64)
            b = bias.detach().to(torch.float64)
            bound = w.abs().sum(1) * x.abs().max() + b.abs()
            if bool((bound <= 2**52).all()) and torch.equal(x, x.round()):
                return F.linear(x, w, b)
        return F.linear(
            inputs.to(torch.int64), weight.to(torch.int64), bias.to(torch.int64)
        )

    def _linear_terms(self, inputs: Tensor, mode: ForwardMode):
        if mode not in ("exact", "ste", "relaxed"):
            raise ValueError("mode must be exact, ste, or relaxed")
        weight, bias = self.discrete_weight(), self.discrete_bias()
        # Keep the hard path integer even during STE training. The soft path
        # is used only for gradients, so cancellation cannot move a hard boundary.
        hard_values = None
        if mode != "relaxed":
            hard_values = self.hard_linear(inputs, weight, bias, mode=mode)
        if mode == "exact":
            values = hard_values
        elif mode == "ste":
            values = F.linear(inputs, _ste(weight, self.weight), _ste(bias, self.bias))
        else:
            values = F.linear(
                inputs,
                self.bounded_weight(),
                self.bias.clamp_min(self.network_config.bias_min),
            )
        return hard_values, values

    def preactivation(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        """Signed affine sum before any clamp or step activation."""
        hard_values, values = self._linear_terms(inputs, mode)
        if mode == "exact":
            return hard_values
        if mode == "relaxed":
            return values
        hard = hard_values.to(values.dtype)
        if not torch.equal(hard.to(torch.int64), hard_values.to(torch.int64)):
            raise ValueError("unclipped STE sum exceeds exact floating-point precision")
        return _ste(hard, values)

    def forward(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        hard_values, values = self._linear_terms(inputs, mode)
        c = self.config
        decision_values = values if hard_values is None else hard_values
        if c.activation == "binary_step":
            hard = (decision_values > 0).to(inputs.dtype)
            temperature = self.network_config.surrogate_temperature
            soft = (
                values if temperature is None else torch.sigmoid(temperature * values)
            )
        else:
            hard = (
                decision_values.round()
                .clamp(c.output_min, c.output_max)
                .to(inputs.dtype)
            )
            # Legacy training uses the identity surrogate even outside the bounds.
            soft = values
        if mode == "exact":
            return hard
        return soft if mode == "relaxed" else _ste(hard, soft)

    @torch.no_grad()
    def project_(self) -> BinaryLayer:
        self.weight.copy_(self.discrete_weight())
        self.bias.copy_(self.discrete_bias())
        return self


class BinaryNetwork(nn.Module):
    """Dense step-function network, independent of the ternary event-ROM model."""

    artifact_format = "mcnn.binary.v1"

    def __init__(self, config: BinaryNetworkConfig) -> None:
        super().__init__()
        self.config = config
        layers = []
        size = config.input_size
        for layer in config.layers:
            layers.append(BinaryLayer(size, layer, network_config=config))
            size = layer.output_size
        self.layers = nn.ModuleList(layers)

    def forward(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        if mode not in ("exact", "ste", "relaxed"):
            raise ValueError("mode must be exact, ste, or relaxed")
        if inputs.ndim != 2 or inputs.shape[1] != self.config.input_size:
            raise ValueError(f"expected [batch, {self.config.input_size}] inputs")
        if (
            not torch.isfinite(inputs).all()
            or (inputs < 0).any()
            or (inputs > self.config.input_max).any()
        ):
            raise ValueError(
                f"inputs must be finite and in [0, {self.config.input_max}]"
            )
        if mode != "relaxed" and not torch.equal(inputs, inputs.round()):
            raise ValueError("exact and ste modes require integer inputs")
        values = inputs.to(dtype=self.layers[0].weight.dtype)
        for layer in self.layers:
            values = layer(values, mode=mode)
        return values

    @torch.no_grad()
    def project_(self) -> BinaryNetwork:
        for layer in self.layers:
            layer.project_()
        return self

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": self.artifact_format,
                "config": self.config.to_dict(),
                "state_dict": self.state_dict(),
            },
            output,
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> BinaryNetwork:
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if artifact.get("format") != cls.artifact_format:
            raise ValueError("unsupported BinaryNetwork artifact format")
        network = cls(BinaryNetworkConfig.from_dict(artifact["config"]))
        network.load_state_dict(artifact["state_dict"])
        return network

    @classmethod
    def from_legacy_state(cls, state: dict, *, input_max: int = 15) -> BinaryNetwork:
        """Import MCNNModel.artifact_state() from commit cd11c1a."""
        rows = state["layers"]
        if not rows:
            raise ValueError("legacy artifact needs at least one layer")
        configs = tuple(
            BinaryLayerConfig(
                output_size=row["weight"].shape[0],
                activation=row.get("activation", "bounded_integer"),
                output_min=_legacy_integer(row.get("output_min", 0)),
                output_max=_legacy_integer(row.get("output_max", 15)),
            )
            for row in rows
        )
        network = cls(
            BinaryNetworkConfig(
                input_size=rows[0]["weight"].shape[1],
                layers=configs,
                input_max=input_max,
                weight_min=state.get("weight_min", -15),
                weight_max=state.get("weight_max", 15),
                bias_min=_legacy_integer(state.get("bias_min", 0)),
            )
        )
        with torch.no_grad():
            for layer, row in zip(network.layers, rows, strict=True):
                if (
                    row["weight"].shape != layer.weight.shape
                    or row["bias"].shape != layer.bias.shape
                ):
                    raise ValueError("inconsistent legacy layer dimensions")
                layer.weight.copy_(row["weight"])
                layer.bias.copy_(row["bias"])
        return network


def _legacy_integer(value: float) -> int:
    if not math.isfinite(value) or value != int(value):
        raise ValueError("legacy bounds must be integral")
    return int(value)
