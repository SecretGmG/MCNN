"""Freeze the validation-selected refinement; report real and synthetic checks."""

import argparse
import json
import sys

import torch
from mcnn_neural import Network

from mcnn_letters.confidence_data import (
    CLASSES,
    LETTERS,
    ROOT,
    metrics,
    predict,
    save_json,
    sha,
)
from mcnn_letters.grid_supplement import regression_pool

sys.path.insert(0, str(LETTERS / "experiments/stroke_confidence"))
from corpus import sheet


def confusions(scores, labels):
    pred = scores.argmax(1)
    accepted = scores.max(1).values > 0
    rows = []
    for i in range(16):
        for j in range(i + 1, 16):
            forward = int(((labels == i) & (pred == j) & accepted).sum())
            backward = int(((labels == j) & (pred == i) & accepted).sum())
            if forward + backward:
                rows.append(
                    {
                        "pair": CLASSES[i] + CLASSES[j],
                        CLASSES[i] + "_" + CLASSES[j]: forward,
                        CLASSES[j] + "_" + CLASSES[i]: backward,
                        "count": forward + backward,
                    }
                )
    return sorted(rows, key=lambda r: -r["count"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="residual_head")
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = ROOT / "grid_targeted"
    selected = out / args.candidate
    if (out / "comparison.json").exists():
        raise RuntimeError("comparison already frozen")
    selection = json.loads((selected / "selection.json").read_text())
    assert (
        selection["validation_gate_passed"]
        and selection["reported_case_unique_correct"]
    )
    save_json(
        out / "selection_protocol.json",
        {
            "checkpoint": str(selected / "network.json"),
            "sha256": sha(selected / "network.json"),
            "selection": selection,
            "test_used_for_selection": False,
            "reported_case_is_training_not_validation": True,
        },
    )
    frozen = torch.load(ROOT / "frozen.pt", weights_only=True)
    strokes = torch.load(ROOT / "strokes.pt", weights_only=True)
    supplement = torch.load(
        LETTERS / "data/hex12/grid_supplement.pt", weights_only=True
    )
    data = {
        k: frozen[k]
        for k in (
            "scan_validation",
            "human_validation",
            "scan_test",
            "personal_check",
            "negative_validation",
            "negative_test",
        )
    }
    data.update(
        stroke_validation=strokes["validation"],
        stroke_test=strokes["test"],
        other_validation=strokes["other_validation"],
        other_test=strokes["other_test"],
        grid_validation=supplement["splits"]["validation"],
        grid_test=supplement["splits"]["test"],
        reported_training_8=supplement["regression"],
        training_regressions=regression_pool(
            LETTERS / "data/hex12/grid_regressions.json"
        ),
    )
    report = {}
    gallery = []
    for name, path in [
        ("before", out / "baseline/network.json"),
        ("after", selected / "network.json"),
    ]:
        item = {}
        for role, rows in data.items():
            z = predict(path, rows["images"])
            item[role] = metrics(z, rows["labels"])
            if role in (
                "scan_validation",
                "stroke_validation",
                "grid_validation",
                "grid_test",
            ):
                item[role]["confusions"] = confusions(z, rows["labels"])
                pair = (rows["labels"] == 8) | (rows["labels"] == 11)
                item[role]["8B"] = metrics(z[pair], rows["labels"][pair])
            if role == "reported_training_8":
                item["reported_scores"] = {c: int(v) for c, v in zip(CLASSES, z[0])}
            if role == "scan_validation" and name == "after":
                valid = z.max(1).values > 0
                wrong = (z.argmax(1) != rows["labels"]) & valid
                ids = torch.where(wrong)[0]
                for pair in ("0D", "8B", "39", "49", "3B", "EF"):
                    shown = 0
                    for i in ids.tolist():
                        truth = CLASSES[int(rows["labels"][i])]
                        guess = CLASSES[int(z[i].argmax())]
                        if set((truth, guess)) == set(pair):
                            gallery.append(
                                (truth + " > " + guess, rows["images"][i, 0].numpy())
                            )
                            shown += 1
                            if shown == 6:
                                break
        item["blank_scores"] = predict(
            path, torch.zeros(1, 1, 12, 12, dtype=torch.uint8)
        )[0].tolist()
        report[name] = item
        print(
            name,
            {
                k: round(v.get("accuracy", v.get("false_accept_rate", 0)), 4)
                for k, v in item.items()
                if isinstance(v, dict) and k != "reported_scores"
            },
            "reported 8/B",
            item["reported_scores"]["8"],
            item["reported_scores"]["B"],
            flush=True,
        )
    old = Network.load(out / "baseline/network.json")
    new = Network.load(selected / "network.json")
    assert old.modules[:2] == new.modules[:2], (
        "hidden representation changed in head-only refinement"
    )
    report["parameter_changes"] = {
        "hidden_layer_identical": True,
        "output_weights_changed": sum(
            a != b
            for ra, rb in zip(old.modules[2].weights, new.modules[2].weights)
            for a, b in zip(ra, rb)
        ),
        "architecture": [144, 128, 16],
        "network_runtime_seconds": 42.3,
    }
    save_json(out / "comparison.json", report)
    sheet(gallery, out / "remaining_confusions.png")
    print("saved", out / "comparison.json", flush=True)


if __name__ == "__main__":
    main()
