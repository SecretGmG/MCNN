"""Publish the reviewed conservative pair correction under the stable name."""

import json
import shutil
from pathlib import Path

from mcnn_binary.v2.stack import load_stack_layout
from mcnn_neural import Network
from mcnn_neural.binary_export import export_binary

from mcnn_letters.checkpointing import atomic_json_save
from mcnn_letters.confidence_data import LETTERS, ROOT, save_json, sha


def main():
    out = ROOT / "grid_targeted"
    protocol = json.loads((out / "selection_protocol.json").read_text())
    selected = Path(protocol["checkpoint"])
    selection = protocol["selection"]
    assert sha(selected) == protocol["sha256"]
    assert (
        selection["validation_gate_passed"]
        and selection["reported_case_unique_correct"]
    )
    graph = Network.load(selected)
    old = Network.load(out / "baseline/network.json")
    assert graph.modules[:2] == old.modules[:2]
    for i in range(16):
        if i in (8, 11):
            continue
        assert graph.modules[2].weights[i] == old.modules[2].weights[i]
        assert tuple(
            t - graph.modules[2].bias[i] for t in graph.modules[3].thresholds[i]
        ) == tuple(t - old.modules[2].bias[i] for t in old.modules[3].thresholds[i])
    model = LETTERS / "models/12x12_digits"
    exports = LETTERS / "exports/12x12_digits"
    # Snapshot the immediate previous deployment for the webapp comparison.
    for suffix in (".schem", ".manifest.json"):
        backup = out / ("baseline/12x12_digits_baseline" + suffix)
        if not backup.exists():
            shutil.copy2(exports / ("12x12_digits" + suffix), backup)
    current = model / "network.json"
    if sha(current) != sha(out / "baseline/network.json"):
        if (
            not current.is_file()
            or Network.load(current).metadata.get("targeted_grid_revision")
            != "pair_preservation"
        ):
            raise RuntimeError("deployed checkpoint changed since experiment snapshot")
    graph.name = "12x12_digits"
    graph.metadata["targeted_grid_revision"] = "pair_preservation"
    graph.metadata["grid_supplement_sha256"] = sha(
        LETTERS / "data/hex12/grid_supplement.pt"
    )
    graph.metadata["grid_regressions_sha256"] = sha(
        LETTERS / "data/hex12/grid_regressions.json"
    )
    assert graph.evaluate([0] * 144) == [0] * 16
    layout = load_stack_layout(out / "baseline/layout.json")
    # Prepare both schematics before switching the model registry.
    paths = {}
    for patch in (False, True):
        name = "12x12_digits" + ("_weights_only" if patch else "")
        schematic, manifest = export_binary(
            graph,
            exports / (name + ".schem"),
            layout=layout,
            with_input_screen=True,
            weights_only=patch,
        )
        paths[name] = {"schematic": str(schematic), "manifest": str(manifest)}
    full, patch = [json.loads(Path(p["manifest"]).read_text()) for p in paths.values()]
    for key in ("paste_origin", "physical_to_logical_inputs", "input_screen"):
        assert full[key] == patch[key]
    atomic_json_save(graph.to_dict(), current)
    save_json(model / "layout.json", layout.to_dict())
    v = selection["validation"]
    scan = v["scan_validation"]
    human = v["human_validation"]
    save_json(
        model / "metrics.json",
        {
            "step": selection["step"],
            "scan_correct": scan["correct"],
            "scan_samples": scan["total"],
            "scan_accuracy": scan["accuracy"],
            "human_correct": human["correct"],
            "human_samples": human["total"],
            "validation": v,
        },
    )
    save_json(
        model / "training_source.json",
        {
            "recipe": "targeted_grid_pair_preservation",
            "selected_sha256": sha(selected),
            "parent_sha256": sha(out / "baseline/network.json"),
            "grid_supplement_sha256": graph.metadata["grid_supplement_sha256"],
            "grid_regressions_sha256": graph.metadata["grid_regressions_sha256"],
            "selection_step": selection["step"],
            "input_order_unchanged": True,
            "hidden_layer_identical": True,
            "only_8_B_output_functions_changed": True,
            "reported_case_used_for_training": True,
            "test_used_for_selection": False,
        },
    )
    registry_path = LETTERS / "artifacts/hex12-clean/models.json"
    registry = json.loads(registry_path.read_text())
    for entry in registry["models"]:
        if entry["id"] == "12x12_digits_baseline":
            entry.update(
                name="12×12 digits · before grid correction",
                checkpoint="../hex12_strokes/grid_targeted/baseline/network.json",
                schematic="../hex12_strokes/grid_targeted/baseline/12x12_digits_baseline.schem",
                validation_accuracy=5285 / 5897,
                validation_scores={
                    "scan": {"correct": 5285, "total": 5897},
                    "drawn": {"correct": 68, "total": 71},
                },
            )
        if entry["id"] == "12x12_digits":
            entry.update(
                name="12×12 digits · grid correction",
                runtime_seconds=full["last_result_rt_from_first_input_torch"] / 10,
                validation_accuracy=scan["accuracy"],
                validation_scores={
                    "scan": {"correct": scan["correct"], "total": scan["total"]},
                    "drawn": {"correct": human["correct"], "total": human["total"]},
                },
            )
    save_json(registry_path, registry)
    save_json(out / "exports.json", paths)
    print("published conservative 8/B correction", flush=True)


if __name__ == "__main__":
    main()
