"""Evaluate selected exact checkpoints and export their individual circuit parts."""

import hashlib
import json
import shutil
from pathlib import Path

import mcschematic
import torch
from experiment import CANDIDATES, Candidate, measure
from mcnn.minecraft_network import physical_order_logical_indices
from mcnn.ram import compile_network_stacked_ram
from mcnn.rom_schematic import save_rom
from mcnn_binary.activation_export import (
    compile_threshold_plan,
    export_threshold_schematic,
    trace_threshold_plan,
)
from mcnn_letters.checkpointing import atomic_json_save
from mcnn_neural import BinaryAffine, MonotonicActivation, Network, Signal
from mcnn_neural.export import export_network

ROOT = Path(__file__).resolve().parent
SELECTED = {
    "28-binary-4": "Best short-run accuracy and one bit per captured feature.",
    "28-binary-2bit": "Half as many filters and feature values as the leading binary design.",
    "28-ternary-4-overlap": "Strongest ternary candidate in the initial short screening.",
}


def blocks(path):
    schem = mcschematic.MCSchematic(str(path))
    positions = schem.getStructure().getBlockStates()
    return sum(
        not schem.getBlockStateAt(pos).startswith("minecraft:air") for pos in positions
    )


def affine_values(stage):
    weights, biases, offsets, lanes = stage.binary_engine(lanes_override=1)
    assert lanes == 1 and len(weights) == len(stage.weight)
    return (
        tuple(map(tuple, weights.tolist())),
        tuple(biases.tolist()),
        tuple(map(tuple, (stage.thresholds + offsets[:, None]).tolist())),
    )


def export_parts(model, destination, data):
    size, kernel, stride, _filters, bits, engine, pad = CANDIDATES[model.name]
    front = model.compiled.stages[0]
    weights, bias, thresholds = affine_values(front)
    plan = compile_threshold_plan(weights, bias, thresholds)
    path, _, front_manifest = export_threshold_schematic(
        plan, destination / "window-filter.schem"
    )
    report = {
        "complete_build": False,
        "window_filter": path.name,
        "filter_manifest": front_manifest.name,
        "filter_non_air_blocks": blocks(path),
        "display_bits": size * size,
        "window_order": "row-major",
        "window_pixel_order": "row-major, top left first",
        "capture_order": "filter-major, then row-major within each filter",
        "window_origins": [
            [y - pad, x - pad]
            for y in range(0, size + 2 * pad - kernel + 1, stride)
            for x in range(0, size + 2 * pad - kernel + 1, stride)
        ],
        "kernel_hw": [kernel, kernel],
        "input_window_bits": kernel * kernel,
        "feature_range": [0, 2**bits - 1],
        "feature_values": model.features,
        "manual_interfaces": ["window feeder", "feature capture and transfer"],
        "output_labels": list("0123456789"),
        "output_range": [0, 15],
    }
    x = data[:16].float()
    expected = front(x, accelerated=True)
    windows = torch.nn.functional.unfold(
        x, (kernel, kernel), padding=pad, stride=stride
    )
    for image, positions in enumerate(windows):
        for j, window in enumerate(positions.T):
            actual = trace_threshold_plan(plan, window.int().tolist())["outputs"]
            assert actual == expected[image].flatten(1)[:, j].tolist()

    front_rt = model.packed.config.timing()["stages"][0]["total_rt"]
    if engine == "binary":
        w, b, t = affine_values(model.compiled.stages[1])
        graph = Network(Signal(len(w[0])), name=model.name + "-head")
        graph.add(BinaryAffine("dense", w, b))
        graph.add(MonotonicActivation("class-scores", t))
        info = export_network(graph, destination / "head")
        schematic = info.parent / json.loads(info.read_text())["parts"][0]["schematic"]
        for f, s in zip(expected.flatten(1), model.exact(x), strict=True):
            inputs = ((f.long()[:, None] >> torch.arange(bits)) & 1).flatten().tolist()
            assert graph.evaluate(inputs) == s.tolist()
        report.update(
            head_schematic=str(schematic.relative_to(destination)),
            head_non_air_blocks=blocks(schematic),
            head_input_rails=len(w[0]),
            head_encoding="binary bits per feature, least significant bit first",
            schedule_seconds=model.packed.config.timing()["cold_seconds"],
        )
        if bits > 1:
            report["manual_interfaces"].append(
                "count readout and 0–3 to two-bit encoding"
            )
        report["manual_interfaces"].append("final survival-count readout")
    else:
        native = model.head
        physical = native.physicality()
        assert physical["within_accumulator_limit"]
        program = compile_network_stacked_ram(native)
        path, info = save_rom(
            destination,
            "ternary-head",
            program,
            {"config": native.config.to_dict(), "program": program.to_dict()},
        )
        assert (
            program.duration_rt
            == native.timing(include_output_handoff=True)["first_result_redstone_ticks"]
        )
        width = native.config.input_size
        report.update(
            head_rom=path.name,
            head_manifest=info.name,
            head_non_air_blocks=blocks(path),
            native_width=width,
            head_input_rails=width,
            head_encoding="one native signal strength per feature",
            physical_slot_to_logical_index=physical_order_logical_indices(
                width
            ).tolist(),
            physicality=physical,
            schedule_seconds=round(
                (
                    front_rt
                    + native.timing(
                        include_input_handoff=True, include_output_handoff=True
                    )["first_result_redstone_ticks"]
                    + 20
                )
                / 10,
                2,
            ),
        )
        report["manual_interfaces"].extend(
            [
                "count readout into native ternary strength",
                "native ternary engine",
                "first ten logical outputs to class selection",
            ]
        )
    report["exported_part_blocks"] = (
        report["filter_non_air_blocks"] + report["head_non_air_blocks"]
    )
    report["timing_scope"] = (
        "Model schedule estimate, excludes unspecified external wiring and readout latency."
    )
    atomic_json_save(report, destination / "export.json")
    return report


def best_checkpoint(name):
    runs = [ROOT / "screen" / name, ROOT / "long" / name, ROOT / "refine" / name]
    options = [
        (torch.load(p / "best.pt", weights_only=True), p)
        for p in runs
        if (p / "best.pt").exists()
    ]
    return max(options, key=lambda item: item[0]["validation"]["objective"])


def finish():
    torch.set_num_threads(1)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    train = torch.load(ROOT / "train-28.pt", weights_only=True)
    test = torch.load(ROOT / "test-28.pt", weights_only=True)
    report = {
        "selection_metric": "50% MNIST, 35% thin PenDigits, 15% thick PenDigits validation",
        "selected_reasons": SELECTED,
        "screen": {},
        "final": {},
    }
    for p in sorted((ROOT / "screen").glob("*/training.json")):
        d = json.loads(p.read_text())
        report["screen"][d["name"]] = {
            "architecture": CANDIDATES[d["name"]],
            "steps": d["steps"],
            "best_validation": max(d["history"], key=lambda h: h["objective"]),
        }
    for name in SELECTED:
        checkpoint, origin = best_checkpoint(name)
        model = Candidate(name)
        model.load_state_dict(checkpoint["state"])
        model.compiled = model.packed.compile()
        target = out / name
        target.mkdir(exist_ok=True)
        if model.head is None:
            compiled_path = target / "packed.pt"
            model.compiled.save(compiled_path, {"classes": list("0123456789")})
        else:
            compiled_path = target / "filter.pt"
            torch.save(
                {
                    "layout": model.compiled.stages[0].layout,
                    "state_dict": model.compiled.stages[0].state_dict(),
                },
                compiled_path,
            )
            model.head.save(target / "native-head.pt")
        shutil.copyfile(origin / "best.pt", target / "training-shadow.pt")
        for kind in ("long", "refine"):
            log = ROOT / kind / name / "training.json"
            if log.exists():
                shutil.copyfile(log, target / f"{kind}-training.json")
        schematic = export_parts(model, target, train["mnist_val"][0])
        scores = {k: measure(model, v) for k, v in test.items()}
        row = {
            "checkpoint": origin.parent.name,
            "validation": checkpoint["validation"],
            "test": scores,
            "circuit": schematic,
            "sha256": hashlib.sha256(compiled_path.read_bytes()).hexdigest(),
        }
        report["final"][name] = row
        print(
            name,
            row["checkpoint"],
            *(f"{v['accuracy']:.2%}" for v in scores.values()),
            schematic["exported_part_blocks"],
            schematic["schedule_seconds"],
            flush=True,
        )
    if (ROOT / "control" / "best.pt").exists():
        control = torch.load(ROOT / "control" / "best.pt", weights_only=True)
        model = Candidate(control["name"])
        model.load_state_dict(control["state"])
        model.compiled = model.packed.compile()
        report["mnist_only_control"] = {
            "validation": control["validation"],
            "test": {k: measure(model, v) for k, v in test.items()},
        }
        shutil.copyfile(
            ROOT / "control" / "training.json", out / "mnist-only-training.json"
        )
        print("MNIST-only control", report["mnist_only_control"], flush=True)
    reference = ROOT / "existing-digits10-reference.json"
    if reference.is_file():
        report["existing_digits10_reference"] = json.loads(reference.read_text())
    atomic_json_save(report, out / "comparison.json")
    shutil.copyfile(ROOT / "data-provenance.json", out / "data-provenance.json")


if __name__ == "__main__":
    finish()
