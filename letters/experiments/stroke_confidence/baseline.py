"""Step 1: snapshot the current model, user split, scans and rejection controls."""

import shutil

import torch
from common import LETTERS, ROOT, metrics, negatives, predict, save_json, sha

from mcnn_letters.curation import CollectionStore
from mcnn_letters.dataset import prepare_current_data
from mcnn_letters.pixel_data import human_pixels


def main():
    torch.set_num_threads(1)
    destination = ROOT / "baseline"
    destination.mkdir(parents=True, exist_ok=True)
    if (ROOT / "frozen.pt").exists():
        raise RuntimeError("baseline already frozen; do not overwrite")
    for name in ("network.json", "layout.json", "metrics.json", "training_source.json"):
        shutil.copy2(LETTERS / "models/12x12_digits" / name, destination / name)
    data, validation, version = prepare_current_data(
        include_grid_drawings=True, reserve_positions=True
    )
    test = torch.load(LETTERS / "data/hex12/test.pt", weights_only=True)
    answers = CollectionStore(LETTERS / "artifacts/hex12-clean/collection").export()[
        "answers"
    ]
    personal_x, personal_y = human_pixels(answers, "personal_check")
    frozen = {
        "train": data["splits"]["train"],
        "grid": data["splits"]["grid"],
        "scan_validation": validation["scan"],
        "human_validation": validation["human"],
        "scan_test": test,
        "personal_check": {"images": personal_x, "labels": personal_y},
    }
    results = {}
    for split, n in (("train", 4096), ("validation", 1024), ("test", 1024)):
        x, families = negatives(
            n, 20261126 + {"train": 0, "validation": 100, "test": 200}[split]
        )
        frozen["negative_" + split] = {
            "images": x,
            "labels": torch.full((n,), -1, dtype=torch.long),
            "families": families,
        }
    torch.save(frozen, ROOT / "frozen.pt")
    for name in (
        "scan_validation",
        "human_validation",
        "scan_test",
        "personal_check",
        "negative_validation",
        "negative_test",
    ):
        rows = frozen[name]
        scores = predict(destination / "network.json", rows["images"])
        results[name] = metrics(scores, rows["labels"])
    results["blank_scores"] = predict(
        destination / "network.json", torch.zeros(1, 1, 12, 12, dtype=torch.uint8)
    )[0].tolist()
    save_json(ROOT / "baseline.json", results)
    save_json(
        ROOT / "baseline_manifest.json",
        {
            "model_sha256": sha(destination / "network.json"),
            "frozen_sha256": sha(ROOT / "frozen.pt"),
            "data_version": version,
            "collection_answers": len(answers),
            "split_sizes": {k: len(v["labels"]) for k, v in frozen.items()},
            "classes": list("0123456789ABCDEF"),
            "architecture": [144, 128, 16],
        },
    )
    print(results, flush=True)


if __name__ == "__main__":
    main()
