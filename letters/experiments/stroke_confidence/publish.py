"""Publish the validation-selected checkpoint under the stable deployment name."""

import json
import shutil
from pathlib import Path

from common import LETTERS, ROOT, save_json, sha
from mcnn_binary.v2.stack import load_stack_layout
from mcnn_neural import Network
from mcnn_neural.binary_export import export_binary
from mcnn_neural.folded import binary_stages

from mcnn_letters.checkpointing import atomic_json_save


def main():
    protocol = json.loads((ROOT / "test_protocol.json").read_text())
    selected = ROOT / protocol.get("selected_run", "refined") / "network.json"
    if (
        not protocol["validation_gate_passed"]
        or sha(selected) != protocol["selected_sha256"]
    ):
        raise ValueError(
            "Only the frozen validation-selected checkpoint may be published"
        )
    selection = protocol["selection"]
    graph = Network.load(selected)
    stages = binary_stages(graph)
    assert len(stages) == 2 and len(stages[0][1].thresholds[0]) == 1
    assert all(
        abs(w) <= 15 for affine, _ in stages for row in affine.weights for w in row
    )
    assert graph.evaluate([0] * 144) == [0] * 16
    assert all(len(row) == 15 for row in stages[-1][1].thresholds)
    registry_path = LETTERS / "artifacts/hex12-clean/models.json"
    registry = json.loads(registry_path.read_text())
    # Keep the frozen baseline available for comparison, outside deployment paths.
    for suffix in (".schem", ".manifest.json"):
        backup = ROOT / ("baseline/12x12_digits_baseline" + suffix)
        original = LETTERS / ("exports/12x12_digits/12x12_digits" + suffix)
        if not backup.exists() and original.exists():
            shutil.copy2(original, backup)
    destination = LETTERS / "models/12x12_digits"
    destination.mkdir(parents=True, exist_ok=True)
    graph.name = "12x12_digits"
    atomic_json_save(graph.to_dict(), destination / "network.json")
    layout = load_stack_layout(ROOT / "baseline/layout.json")
    save_json(destination / "layout.json", layout.to_dict())
    v = selection["validation"]
    scan = v["scan_validation"]
    human = v["human_validation"]
    save_json(
        destination / "metrics.json",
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
        destination / "training_source.json",
        {
            "recipe": "stroke_confidence_v1",
            "selected_model_sha256": sha(selected),
            "baseline_sha256": sha(ROOT / "baseline/network.json"),
            "data_sha256": sha(ROOT / "frozen.pt"),
            "stroke_data_sha256": sha(ROOT / "strokes.pt"),
            "step": selection["step"],
            "cross_source_rasters_removed": json.loads(
                (selected.parent / "protocol.json").read_text()
            ).get("cross_source_rasters_removed", {}),
            "test_used_for_selection": False,
        },
    )
    output = LETTERS / "exports/12x12_digits"
    exports = {}
    for weights_only in (False, True):
        name = "12x12_digits" + ("_weights_only" if weights_only else "")
        schematic, manifest = export_binary(
            graph,
            output / (name + ".schem"),
            layout=layout,
            with_input_screen=True,
            weights_only=weights_only,
        )
        exports[name] = {"schematic": str(schematic), "manifest": str(manifest)}
    full, patch = [
        json.loads(Path(e["manifest"]).read_text()) for e in exports.values()
    ]
    for key in ("paste_origin", "physical_to_logical_inputs", "input_screen"):
        assert full[key] == patch[key], key
    save_json(ROOT / "exports.json", exports)
    old = next(
        e
        for e in registry["models"]
        if e["id"] in ("12x12_digits_baseline", "12x12_digits")
    )
    baseline = {
        **old,
        "id": "12x12_digits_baseline",
        "name": "12×12 digits · previous model",
        "checkpoint": "../hex12_strokes/baseline/network.json",
        "schematic": "../hex12_strokes/baseline/12x12_digits_baseline.schem",
        "validation_accuracy": 5356 / 5897,
        "validation_scores": {
            "scan": {"correct": 5356, "total": 5897},
            "drawn": {"correct": 68, "total": 71},
        },
    }
    entry = {
        "id": "12x12_digits",
        "kind": "folded",
        "name": "12×12 digits · stroke confidence",
        "checkpoint": "../../models/12x12_digits/network.json",
        "runtime_seconds": full["last_result_rt_from_first_input_torch"] / 10,
        "validation_accuracy": scan["accuracy"],
        "validation_scores": {
            "scan": {"correct": scan["correct"], "total": scan["total"]},
            "drawn": {"correct": human["correct"], "total": human["total"]},
        },
        "schematic": "../../exports/12x12_digits/12x12_digits.schem",
    }
    registry.update(
        default="12x12_digits",
        recommended="12x12_digits",
        collection_model="12x12_digits",
        models=[baseline, entry],
        benchmark="Accuracy includes rejected valid drawings. Confidence outputs are integer evidence 0–15, not percentages.",
    )
    save_json(registry_path, registry)
    # Remove only the transient deployment directories created by this experiment.
    for folder in ("models/12x12_digits_confidence", "exports/12x12_digits_confidence"):
        path = LETTERS / folder
        if path.exists():
            shutil.rmtree(path)
    print("published stable deployment 12x12_digits", flush=True)


if __name__ == "__main__":
    main()
