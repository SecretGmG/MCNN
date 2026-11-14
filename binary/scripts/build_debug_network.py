"""Generate exact model artifacts, intermediate traces and a complete truth table."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import torch

from mcnn_binary.debug import build_debug_network
from mcnn_binary.portable import infer, portable_model, save_portable_model
from mcnn_binary.v1.schematic import export_network


def build(output: Path) -> None:
    network = build_debug_network()
    output.mkdir(parents=True, exist_ok=True)
    network.save(output / "model.pt")
    save_portable_model(network, output / "model.json")
    export_network(network, output / "network.schem")
    model = portable_model(network)
    traces = []
    for inputs in itertools.product((0, 1), repeat=3):
        values = torch.tensor([inputs], dtype=torch.float32)
        layers = []
        for layer in network.layers:
            preactivation = values @ layer.discrete_weight().T + layer.discrete_bias()
            values = layer(values, mode="exact")
            layers.append(
                {
                    "preactivation": preactivation[0].int().tolist(),
                    "output": values[0].int().tolist(),
                }
            )
        result = values[0].int().tolist()
        if result != infer(model, list(inputs)):
            raise AssertionError("portable and tensor inference disagree")
        traces.append({"input": list(inputs), "layers": layers, "output": result})
    with (output / "truth-table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "x",
                "y",
                "distractor",
                "xor",
                "and",
                "or",
                "nor",
                "logic_code",
                "upper_clip",
                "signed_clip",
            ]
        )
        for trace in traces:
            writer.writerow(
                [*trace["input"], *trace["layers"][1]["output"], *trace["output"]]
            )
    (output / "traces.json").write_text(json.dumps(traces, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/v1/debug"))
    build(parser.parse_args().output)
