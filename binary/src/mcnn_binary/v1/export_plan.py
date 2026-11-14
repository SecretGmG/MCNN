"""Compile discrete model parameters into a validated physical signal plan."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..constants import ConstantSource, constant_encoding
from ..network import BinaryNetwork
from ..portable import portable_model, validate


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
    constant_source: ConstantSource = "barrel"

    def to_dict(self) -> dict:
        return {
            "format": "mcnn.binary.schematic.v1",
            "constant_source": self.constant_source,
            "constant_max_signal": constant_encoding(self.constant_source).max_signal,
            "layers": [
                asdict(layer)
                | {
                    "bias_constants": [
                        layer.bias_position(i) for i in range(len(layer.neurons))
                    ],
                    **(
                        {
                            "bias_barrels": [
                                layer.bias_position(i)
                                for i in range(len(layer.neurons))
                            ]
                        }
                        if self.constant_source == "barrel"
                        else {}
                    ),
                    "output_taps": [
                        layer.output_position(i) for i in range(len(layer.neurons))
                    ],
                }
                for layer in self.layers
            ],
        }


def compile_affine_layer(
    weights,
    bias,
    *,
    x=0,
    activation="raw_affine",
    constant_source="bookshelf",
    layer_index=0,
):
    """Calibrate integer binary-input rows without constructing a trainable model."""
    maximum = constant_encoding(constant_source).max_signal
    if not weights or not weights[0] or len(weights) != len(bias):
        raise ValueError("need nonempty matching affine weights and biases")
    size = len(weights[0])
    if (
        any(len(row) != size for row in weights)
        or any(type(v) is not int for row in weights for v in row)
        or any(type(v) is not int for v in bias)
    ):
        raise ValueError("affine rows must contain matching integer parameters")
    neurons = []
    for output, (row, value) in enumerate(zip(weights, bias, strict=True)):
        polarity = 1 if output % 2 == 0 else -1
        signals = tuple(15 + polarity * weight if weight else None for weight in row)
        if any(signal is not None and not 0 <= signal <= maximum for signal in signals):
            low, high = (-15, maximum - 15) if polarity == 1 else (15 - maximum, 15)
            raise ValueError(
                f"layer {layer_index}, neuron {output}: weights must be in [{low}, {high}] for {constant_source}"
            )
        offset = sum(
            signal if polarity == 1 else 15 for signal in signals if signal is not None
        )
        calibrated = value + offset
        if not 0 <= calibrated <= maximum:
            raise ValueError(
                f"layer {layer_index}, neuron {output}: calibrated bias {calibrated} is outside {constant_source} capacity [0, {maximum}]"
            )
        neurons.append(NeuronPlan(tuple(row), value, signals, calibrated))
    return LayerPlan(x, size, activation, tuple(neurons))


def compile_export_plan(
    network: BinaryNetwork, *, constant_source: ConstantSource = "barrel"
) -> ExportPlan:
    """Reject unsupported arithmetic before any blocks or files are generated."""
    constant_encoding(constant_source)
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
        layers.append(
            compile_affine_layer(
                row["weights"],
                row["bias"],
                x=x,
                activation="binary_step" if binary else "bounded_integer",
                constant_source=constant_source,
                layer_index=index,
            )
        )
        x += 2 * size
        size = layer.output_size
    return ExportPlan(tuple(layers), constant_source)


def trace_export_plan(plan: ExportPlan, inputs: list[int]) -> list[dict]:
    """Evaluate the physical monotone subtraction path using Python integers.

    Even rows subtract 15 for a true input and their stored constant otherwise;
    odd rows swap those choices. Inactive modules subtract nothing. Every step
    clips at zero, so all physical intermediate values stay in [0, initial].
    """
    if len(inputs) != plan.layers[0].input_size or any(
        type(x) is not int or x not in (0, 1) for x in inputs
    ):
        raise ValueError("expected binary inputs matching the plan width")
    values = inputs
    stages = []
    for layer in plan.layers:
        traces, outputs = [], []
        for output, neuron in enumerate(layer.neurons):
            accumulator = neuron.bias_signal
            residuals, costs = [accumulator], []
            for bit, signal in zip(values, neuron.weight_signals, strict=True):
                cost = (
                    0
                    if signal is None
                    else (
                        (15 if bit else signal)
                        if output % 2 == 0
                        else (signal if bit else 15)
                    )
                )
                accumulator = max(0, accumulator - cost)
                costs.append(cost)
                residuals.append(accumulator)
            value = (
                int(accumulator > 0)
                if layer.activation == "binary_step"
                else min(15, accumulator)
            )
            outputs.append(value)
            traces.append({"costs": costs, "residuals": residuals, "output": value})
        stages.append({"inputs": values, "neurons": traces, "outputs": outputs})
        values = outputs
    return stages
