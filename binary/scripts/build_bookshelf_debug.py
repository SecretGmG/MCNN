"""Generate the large-weight bookshelf circuit and exhaustive acceptance traces."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import torch

from mcnn_binary.bookshelf_debug import OUTPUT_NAMES, build_bookshelf_debug_network
from mcnn_binary.v1.export_plan import compile_export_plan, trace_export_plan
from mcnn_binary.portable import infer, portable_model, save_portable_model
from mcnn_binary.v1.schematic import export_network


@torch.no_grad()
def build(output: Path) -> None:
    network = build_bookshelf_debug_network()
    plan = compile_export_plan(network, constant_source="bookshelf")
    model = portable_model(network)
    traces = []
    for inputs in itertools.product((0, 1), repeat=3):
        physical = trace_export_plan(plan, list(inputs))
        values = torch.tensor([inputs], dtype=torch.float64)
        stages = []
        for layer in network.layers:
            preactivation = values.to(torch.int64) @ layer.discrete_weight().to(
                torch.int64
            ).T + layer.discrete_bias().to(torch.int64)
            values = layer(values, mode="exact")
            stages.append(
                {
                    "preactivation": preactivation[0].tolist(),
                    "outputs": values[0].to(torch.int64).tolist(),
                }
            )
        result = values[0].to(torch.int64).tolist()
        expected = [
            4 * (inputs[0] and not inputs[1]) + 8 * (not inputs[0] and inputs[1]),
            7,
            1,
            0,
        ]
        if (
            result != expected
            or result != infer(model, list(inputs))
            or result != physical[-1]["outputs"]
        ):
            raise AssertionError(
                "tensor, portable, physical trace, and truth table disagree"
            )
        traces.append(
            {
                "inputs": inputs,
                "stages": stages,
                "physical": physical,
                "outputs": result,
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    network.save(output / "model.pt")
    save_portable_model(network, output / "model.json")
    export_network(network, output / "network.schem", constant_source="bookshelf")
    (output / "traces.json").write_text(json.dumps(traces, indent=2) + "\n")
    with (output / "truth-table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["x", "y", "distractor", *OUTPUT_NAMES])
        for trace in traces:
            writer.writerow([*trace["inputs"], *trace["outputs"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/v1/bookshelf_debug")
    )
    build(parser.parse_args().output)
