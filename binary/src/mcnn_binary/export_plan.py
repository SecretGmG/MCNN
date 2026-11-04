"""Compile discrete model parameters into a validated physical signal plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .network import BinaryNetwork
from .portable import portable_model, validate
from .signals import MAX_SIGNAL


@dataclass(frozen=True)
class NeuronPlan:
    weights: tuple[int, ...]
    bias: int
    weight_signals: tuple[int | None, ...]
    bias_signal: int


@dataclass(frozen=True)
class LayerPlan:
    x: int
    input_size: int
    activation: str
    neurons: tuple[NeuronPlan, ...]

    def module_origin(self, output: int, source: int) -> tuple[int, int, int]:
        return (self.x + output + 2 * source, output, 0)

    def bias_position(self, output: int) -> tuple[int, int, int]:
        return (self.x + output - 1, output + 1, 0)

    def output_position(self, output: int) -> tuple[int, int, int]:
        return (self.x + output + 2 * self.input_size - 1, output + 1, -1)


@dataclass(frozen=True)
class ExportPlan:
    layers: tuple[LayerPlan, ...]

    def to_dict(self) -> dict:
        return {
            "format": "mcnn.binary.schematic.v1",
            "layers": [
                asdict(layer)
                | {
                    "bias_barrels": [
                        layer.bias_position(i) for i in range(len(layer.neurons))
                    ],
                    "output_taps": [
                        layer.output_position(i) for i in range(len(layer.neurons))
                    ],
                }
                for layer in self.layers
            ],
        }


def compile_export_plan(network: BinaryNetwork) -> ExportPlan:
    """Reject unsupported arithmetic before any blocks or files are generated."""
    model = portable_model(network)
    config = validate(model)
    if config.input_max != 1:
        raise ValueError("schematic inputs must be binary: set input_max=1")
    layers = []
    size, x = config.input_size, 0
    for index, (row, layer) in enumerate(
        zip(model["layers"], config.layers, strict=True)
    ):
        binary = layer.activation == "binary_step" or (
            layer.activation == "bounded_integer"
            and (layer.output_min, layer.output_max) == (0, 1)
        )
        if index < len(config.layers) - 1 and not binary:
            raise ValueError(f"layer {index}: hidden schematic outputs must be binary")
        if not binary and (layer.output_min, layer.output_max) != (0, 15):
            raise ValueError(f"layer {index}: analog outputs must use bounds [0, 15]")
        neurons = []
        for output, (weights, bias) in enumerate(
            zip(row["weights"], row["bias"], strict=True)
        ):
            if any(not -15 <= weight <= 15 for weight in weights):
                raise ValueError(
                    f"layer {index}, neuron {output}: weights must be in [-15, 15]"
                )
            # Alternate physical row polarity. None omits a module's calibrated
            # branch; signal zero is a real, populated branch for endpoint weights.
            polarity = 1 if output % 2 == 0 else -1
            signals = tuple(
                15 + polarity * weight if weight else None for weight in weights
            )
            offset = sum(
                signal if polarity == 1 else 15
                for signal in signals
                if signal is not None
            )
            bias_signal = bias + offset
            if not 0 <= bias_signal <= MAX_SIGNAL:
                raise ValueError(
                    f"layer {index}, neuron {output}: calibrated bias {bias_signal} "
                    f"is outside barrel capacity [0, {MAX_SIGNAL}]"
                )
            neurons.append(NeuronPlan(tuple(weights), bias, signals, bias_signal))
        layers.append(
            LayerPlan(
                x, size, "binary_step" if binary else "bounded_integer", tuple(neurons)
            )
        )
        x += 2 * size
        size = layer.output_size
    return ExportPlan(tuple(layers))
