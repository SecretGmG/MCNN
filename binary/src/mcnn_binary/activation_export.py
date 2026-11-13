"""Exact affine + ordered-threshold subtraction tails; count readout is user supplied."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mcschematic

from .constants import ConstantSource, constant_encoding
from .export_plan import LayerPlan, compile_affine_layer
from .schematic import CircuitBuilder


@dataclass(frozen=True)
class ActivationRow:
    thresholds: tuple[int, ...]
    shift: int
    subtractions: tuple[int, ...]


@dataclass(frozen=True)
class ThresholdExportPlan:
    affine: LayerPlan
    rows: tuple[ActivationRow, ...]
    constant_source: ConstantSource

    def to_dict(self):
        layer = self.affine
        neurons = []
        for i, (neuron, row) in enumerate(zip(layer.neurons, self.rows, strict=True)):
            stages = []
            for j, signal in enumerate(row.subtractions):
                x, y, z = layer.module_origin(i, layer.input_size + j)
                stages.append(
                    {
                        "index": j,
                        "subtract": signal,
                        "comparator": [x, y + 1, z],
                        "constant_reader": [x, y + 1, z + 1],
                        "constant": [x, y + 1, z + 2],
                        "output_block": [x + 1, y + 1, z],
                    }
                )
            neurons.append(
                {
                    "index": i,
                    "weights": list(neuron.weights),
                    "affine_bias_after_shift": neuron.bias,
                    "initial_signal": neuron.bias_signal,
                    "bias_position": list(layer.bias_position(i)),
                    "thresholds_before_shift": list(row.thresholds),
                    "activation_shift": row.shift,
                    "output_range": [0, len(row.thresholds)],
                    "stages": stages,
                }
            )
        return {
            "format": "mcnn.binary.threshold_schematic.v1",
            "constant_source": self.constant_source,
            "input_size": layer.input_size,
            "paste_origin": [0, 0, 0],
            "input_control_blocks": [[layer.x + 2 * i, -3, 2] for i in range(layer.input_size)],
            "activation_anchor": [layer.x + 2 * layer.input_size, 0, 0],
            "neurons": neurons,
            "semantics": "output = count(raw_affine > original threshold); strict >; equality is off",
            "readout": "Not included. Count positive activation-tail comparators only; do not count affine comparators.",
            "bias_note": "Full schematic includes required bias shifts. For the tail-only overlay apply listed initial_signal bias constants if activation_shift is nonzero.",
            "layout": "Same two-block chain pitch; ungated side comparators read constants at z+2, one block closer than gated weights at z+3.",
            "hardware_validation": "Integer trace and geometry checked; not simulated in Minecraft.",
            "timing_status": "The placed activation tail and user count-readout have not been timed in-game; previous arbitrary-activation latency estimates are not a measured runtime for this schematic.",
        }


def compile_threshold_plan(
    weights, bias, thresholds, *, constant_source: ConstantSource = "bookshelf"
):
    """Thresholds refer to the supplied affine sum (including supplied bias).

    Shift bias AND thresholds together if a threshold is negative. This preserves
    every strict comparison and avoids asking a container for a negative signal.
    """
    maximum = constant_encoding(constant_source).max_signal
    if len(thresholds) != len(weights) or len(bias) != len(weights):
        raise ValueError("threshold rows must match affine outputs")
    rows = []
    shifted_bias = []
    for value, ts in zip(bias, thresholds, strict=True):
        if (
            type(value) is not int
            or not 1 <= len(ts) <= 15
            or any(type(t) is not int for t in ts)
        ):
            raise ValueError(
                "need integer bias and 1..15 integer thresholds per output"
            )
        if any(b < a for a, b in zip(ts, ts[1:])):
            raise ValueError("thresholds must be nondecreasing")
        shift = max(0, -ts[0], -value)
        deltas = (ts[0] + shift, *(b - a for a, b in zip(ts, ts[1:])))
        if any(not 0 <= d <= maximum for d in deltas):
            raise ValueError("activation subtraction exceeds constant capacity")
        rows.append(ActivationRow(tuple(ts), shift, tuple(deltas)))
        shifted_bias.append(value + shift)
    affine = compile_affine_layer(
        weights, shifted_bias, constant_source=constant_source
    )
    return ThresholdExportPlan(affine, tuple(rows), constant_source)


def trace_threshold_plan(plan, inputs):
    if len(inputs) != plan.affine.input_size or any(
        type(v) is not int or v not in (0, 1) for v in inputs
    ):
        raise ValueError("expected matching binary inputs")
    outputs = []
    traces = []
    for i, (neuron, row) in enumerate(zip(plan.affine.neurons, plan.rows, strict=True)):
        residual = neuron.bias_signal
        affine_trace = [residual]
        for bit, signal in zip(inputs, neuron.weight_signals, strict=True):
            cost = (
                0
                if signal is None
                else (15 if bit else signal)
                if i % 2 == 0
                else (signal if bit else 15)
            )
            residual = max(0, residual - cost)
            affine_trace.append(residual)
        tail = []
        for delta in row.subtractions:
            residual = max(0, residual - delta)
            tail.append(residual)
        count = sum(value > 0 for value in tail)
        original_sum = (
            sum(w * x for w, x in zip(neuron.weights, inputs, strict=True))
            + neuron.bias
            - row.shift
        )
        assert count == sum(original_sum > t for t in row.thresholds)
        outputs.append(count)
        traces.append({"affine": affine_trace, "activation": tail, "output": count})
    return {"outputs": outputs, "neurons": traces}


def build_threshold_schematic(plan, *, activation_only=False):
    builder = CircuitBuilder(plan.constant_source)
    layer = plan.affine
    if not activation_only:
        for source in range(layer.input_size):
            builder.input_source(source)
    for i, (neuron, row) in enumerate(zip(layer.neurons, plan.rows, strict=True)):
        if not activation_only:
            for source, signal in enumerate(neuron.weight_signals):
                builder.weight_module(layer.module_origin(i, source), signal)
            builder.schematic.setBlock(
                layer.bias_position(i), builder.constant_block(neuron.bias_signal)
            )
        for j, delta in enumerate(row.subtractions):
            x, y, z = layer.module_origin(i, layer.input_size + j)
            if activation_only:
                x -= layer.x + 2 * layer.input_size
            builder.activation_module((x, y, z), delta)
    return builder.schematic


def export_threshold_schematic(plan, path, *, metadata=None):
    path = Path(path).with_suffix(".schem")
    path.parent.mkdir(parents=True, exist_ok=True)
    full = build_threshold_schematic(plan)
    tail = build_threshold_schematic(plan, activation_only=True)
    tail_path = path.with_name(path.stem + ".activation.schem")
    for schematic, target in ((full, path), (tail, tail_path)):
        schematic.save(str(target.parent), target.stem, mcschematic.Version.JE_1_21_5)
    manifest = plan.to_dict()
    manifest["metadata"] = metadata or {}
    manifest["activation_only"] = {
        "schematic": tail_path.name,
        "paste_anchor_in_full_schematic": manifest["activation_anchor"],
        "note": "Tail-only schematic uses a local origin at the first activation-module support. It has no input gates, affine weights, or readout.",
    }
    for key, schematic in (("full_bounds", full), ("activation_only_bounds", tail)):
        low, high = schematic.getStructure().getBounds()
        manifest[key] = {"min": low, "max": high}
    manifest_path = path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path, tail_path, manifest_path
