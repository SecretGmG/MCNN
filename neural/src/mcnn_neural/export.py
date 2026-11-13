"""Compile maximal compatible sections, with explicit unavoidable interfaces."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import mcschematic
import torch
from mcnn.minecraft_network import MinecraftNetwork, MinecraftNetworkConfig
from mcnn.ram import compile_network_stacked_ram
from mcnn.rom_schematic import save_rom
from mcnn_binary.activation_export import compile_threshold_plan
from mcnn_binary.schematic import CircuitBuilder

from .builder import BinaryAffine, EncodeBits, MonotonicActivation, Network, Ternary


@dataclass
class Section:
    engine: str
    names: list
    input_signal: object
    output_signal: object
    plans: list = field(default_factory=list)
    native: object = None
    lowerings: list = field(default_factory=list)


def _join_ternary(first, second):
    if (
        first.config.input_size != second.config.input_size
        or first.config.accumulator_limit != second.config.accumulator_limit
    ):
        return None
    cfg = MinecraftNetworkConfig(
        input_size=first.config.input_size,
        input_max=first.config.input_max,
        layers=first.config.layers + second.config.layers,
        accumulator_limit=first.config.accumulator_limit,
    )
    joined = MinecraftNetwork(cfg)
    sources = list(first.layers) + list(second.layers)
    with torch.no_grad():
        for target, source in zip(joined.layers, sources, strict=True):
            weight = source.discrete_weight()
            # Sparse schedules may not cover the same edges after rephasing.
            if ((weight != 0) & ~target.connection_mask).any():
                return None
            target.weight.copy_(weight)
            target.bias.copy_(source.encoded_bias(rounded=True))
            target.threshold.copy_(source.ordered_post_bias_thresholds(rounded=True))
    if not joined.physicality()["within_accumulator_limit"]:
        return None
    return joined


def plan_export(network: Network, *, constant_source="bookshelf"):
    # Revalidate, including models constructed from portable JSON.
    network = Network.from_dict(network.to_dict())
    sections = []
    boundaries = []
    pending = []
    elided = []
    i = 0

    def add(section, reason):
        if sections or pending:
            boundaries.append(
                {
                    "from_part": len(sections) - 1 if sections else None,
                    "to_part": len(sections),
                    "reason": reason,
                    "adapters": [m.to_dict() for m in pending],
                    "input": asdict(
                        sections[-1].output_signal if sections else network.input
                    ),
                    "output": asdict(section.input_signal),
                    "target_encoding": "hex strengths"
                    if section.engine == "ternary"
                    else "binary control blocks",
                    "hardware_status": "explicit external interface; no connection is silently generated",
                }
            )
        pending.clear()
        sections.append(section)

    while i < len(network.modules):
        module = network.modules[i]
        if isinstance(module, EncodeBits):
            if (
                module.bits == 1
                and not module.complements
                and network.signals[i].maximum == 1
            ):
                elided.append(module.name)
            else:
                pending.append(module)
            i += 1
            continue
        if isinstance(module, BinaryAffine):
            if i + 1 >= len(network.modules) or not isinstance(
                network.modules[i + 1], MonotonicActivation
            ):
                raise ValueError(
                    f"{module.name}: hardware export requires an explicit MonotonicActivation after binary arithmetic"
                )
            activation = network.modules[i + 1]
            plan = None
            folded = None
            if (
                len(pending) == 1
                and isinstance(pending[0], EncodeBits)
                and pending[0].bits == 1
                and pending[0].complements
                and sections
                and sections[-1].engine == "binary"
                and sections[-1].output_signal.maximum == 1
            ):
                # w*x + v*(1-x) == (w-v)*x + v. Only lower this when
                # resulting coefficients/bias still fit the real physical rows.
                weights = tuple(
                    tuple(row[j] - row[j + 1] for j in range(0, len(row), 2))
                    for row in module.weights
                )
                bias = tuple(
                    b + sum(row[1::2])
                    for b, row in zip(module.bias, module.weights, strict=True)
                )
                try:
                    folded = compile_threshold_plan(
                        weights,
                        bias,
                        activation.thresholds,
                        constant_source=constant_source,
                    )
                except ValueError:
                    folded = None
                if folded is not None:
                    sections[-1].lowerings.append(
                        {
                            "module": pending[0].name,
                            "operation": "complement pairs folded into next affine weights and bias",
                        }
                    )
                    plan = folded
                    pending.clear()
            if plan is None:
                plan = compile_threshold_plan(
                    module.weights,
                    module.bias,
                    activation.thresholds,
                    constant_source=constant_source,
                )
            names = [module.name, activation.name]
            output = network.signals[i + 2]
            if (
                sections
                and sections[-1].engine == "binary"
                and not pending
                and sections[-1].output_signal.maximum == 1
            ):
                previous = sections[-1]
                last = previous.plans[-1]
                x = last.affine.x + 2 * (
                    last.affine.input_size + len(last.rows[0].thresholds)
                )
                plan = replace(plan, affine=replace(plan.affine, x=x))
                previous.plans.append(plan)
                previous.names.extend(names)
                previous.output_signal = output
            else:
                add(
                    Section("binary", names, network.signals[i], output, [plan]),
                    "explicit bit encoding required"
                    if pending
                    else "engine interface changes to binary controls",
                )
            i += 2
            continue
        if isinstance(module, Ternary):
            merged = None
            if sections and sections[-1].engine == "ternary" and not pending:
                merged = _join_ternary(sections[-1].native, module.network)
            if merged is not None:
                sections[-1].native = merged
                sections[-1].names.append(module.name)
                sections[-1].output_signal = network.signals[i + 1]
            else:
                reason = (
                    "explicit bit encoding required"
                    if pending
                    else "survival-count/binary controls to native hex engine interface"
                )
                if sections and sections[-1].engine == "ternary" and not pending:
                    reason = "sparse cyclic schedules cannot share a tower without changing supported weights"
                add(
                    Section(
                        "ternary",
                        [module.name],
                        network.signals[i],
                        network.signals[i + 1],
                        native=module.network,
                    ),
                    reason,
                )
            i += 1
            continue
        raise ValueError(f"{module.name}: orphan or unsupported activation module")
    if pending:
        boundaries.append(
            {
                "from_part": len(sections) - 1 if sections else None,
                "to_part": None,
                "reason": "terminal explicit bit encoder requires external hardware",
                "adapters": [m.to_dict() for m in pending],
            }
        )
    # Preflight every ROM before creating an output directory.
    for section in sections:
        if section.engine == "ternary":
            program = compile_network_stacked_ram(section.native)
            expected = section.native.timing(include_output_handoff=True)[
                "first_result_redstone_ticks"
            ]
            if program.duration_rt != expected:
                raise ValueError(
                    "ternary ROM timing does not match the native schedule"
                )
    return sections, boundaries, elided


def _build_binary(section, constant_source):
    builder = CircuitBuilder(constant_source)
    for source in range(section.plans[0].affine.input_size):
        builder.input_source(source)
    for index, plan in enumerate(section.plans):
        layer = plan.affine
        delays = []
        for output, (neuron, activation) in enumerate(
            zip(layer.neurons, plan.rows, strict=True)
        ):
            for source, signal in enumerate(neuron.weight_signals):
                builder.weight_module(layer.module_origin(output, source), signal)
            builder.schematic.setBlock(
                layer.bias_position(output), builder.constant_block(neuron.bias_signal)
            )
            for j, delta in enumerate(activation.subtractions):
                builder.activation_module(
                    layer.module_origin(output, layer.input_size + j), delta
                )
            if index < len(section.plans) - 1:
                delays.append(
                    builder.route_hidden_output(
                        layer.x
                        + output
                        + 2 * (layer.input_size + len(activation.subtractions)),
                        output,
                    )
                )
        if delays:
            next_layer = section.plans[index + 1].affine
            for output, delay in enumerate(delays):
                builder.connector(next_layer.x + 2 * output, max(delays) - delay)
    return builder.schematic


def export_network(network, path, *, constant_source="bookshelf"):
    sections, boundaries, elided = plan_export(network, constant_source=constant_source)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    network.save(path / "network.json")
    parts = []
    for index, section in enumerate(sections):
        stem = f"part-{index:02d}-{section.engine}"
        if section.engine == "binary":
            schematic = _build_binary(section, constant_source)
            schematic.save(str(path), stem, mcschematic.Version.JE_1_21_5)
            layers = [p.to_dict() for p in section.plans]
            for layer in layers[:-1]:
                layer["readout"] = (
                    "Binary survival output is normalized and routed internally to the next layer."
                )
            details = {
                "format": "mcnn.binary.section.v1",
                "layers": layers,
                "scope": "Complete binary affine and activation sections; terminal survival-count readout is user supplied.",
            }
            (path / f"{stem}.json").write_text(json.dumps(details, indent=2) + "\n")
        else:
            program = compile_network_stacked_ram(section.native)
            save_rom(
                path,
                stem,
                program,
                {
                    "config": section.native.config.to_dict(),
                    "program": program.to_dict(),
                    "scope": "Event ROM for the existing native ternary compute engine.",
                },
            )
        parts.append(
            {
                "index": index,
                "engine": section.engine,
                "modules": section.names,
                "lowerings": section.lowerings,
                "schematic": stem + ".schem",
                "manifest": stem + ".json",
                "input": asdict(section.input_signal),
                "physical_input": "hex strengths for existing ternary engine"
                if section.engine == "ternary"
                else "binary control blocks",
                "physical_output": "native hex strengths"
                if section.engine == "ternary"
                else "activation comparator survival prefix",
                "output": asdict(section.output_signal),
            }
        )
    manifest = {
        "format": "mcnn.network.export.v1",
        "network": "network.json",
        "parts": parts,
        "boundaries": boundaries,
        "elided_identity_modules": elided,
        "input": asdict(network.input),
        "output": asdict(network.signals[-1]),
        "internal_interfaces_complete": not boundaries,
        "terminal_readout": "user supplied survival-count readout"
        if network.signals[-1].encoding == "count"
        else "native output interface",
        "validation": "Arithmetic, type contracts and schematic structure checked; not simulated or timed in Minecraft.",
    }
    target = path / "export.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    return target
