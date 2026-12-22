"""Refresh displayed native-grid validation counts without altering weights."""

import json

import torch

from mcnn_letters.confidence_data import LETTERS, ROOT, metrics, predict, save_json
from mcnn_letters.curation import CollectionStore
from mcnn_letters.pixel_data import human_pixels


def main():
    torch.set_num_threads(1)
    answers = CollectionStore(LETTERS / "artifacts/hex12-clean/collection").export()[
        "answers"
    ]
    images, labels = human_pixels(answers, "validation")
    out = ROOT / "grid_targeted"
    report = {}
    for name, path in [
        ("before", out / "baseline/network.json"),
        ("after", LETTERS / "models/12x12_digits/network.json"),
    ]:
        report[name] = metrics(predict(path, images), labels)
    save_json(out / "live_user_validation.json", report)
    registry_path = LETTERS / "artifacts/hex12-clean/models.json"
    registry = json.loads(registry_path.read_text())
    for entry in registry["models"]:
        key = "after" if entry["id"] == "12x12_digits" else "before"
        result = report[key]
        entry["validation_scores"]["drawn"] = {
            "correct": result["correct"],
            "total": result["total"],
        }
    save_json(registry_path, registry)
    p = LETTERS / "models/12x12_digits/metrics.json"
    m = json.loads(p.read_text())
    m["frozen_human_correct"] = m["human_correct"]
    m["frozen_human_samples"] = m["human_samples"]
    m["human_correct"] = report["after"]["correct"]
    m["human_samples"] = len(labels)
    m["latest_human_validation"] = report["after"]
    save_json(p, m)
    print(report, flush=True)


if __name__ == "__main__":
    main()
