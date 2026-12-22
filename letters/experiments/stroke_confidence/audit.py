"""Report exact raster overlaps across sources, before and after filtering."""

import json

import torch
from common import ROOT, save_json

from mcnn_letters.confidence_data import separate_training_rasters


def main():
    torch.set_num_threads(1)
    data = torch.load(ROOT / "frozen.pt", weights_only=True)
    strokes = torch.load(ROOT / "strokes.pt", weights_only=True)

    def keys(split):
        return [row.tobytes() for row in split["images"].byte().numpy()]

    def overlaps():
        train = (
            set(keys(data["train"]))
            | set(keys(data["grid"]))
            | set(keys(strokes["train"]))
        )
        return {
            name: {
                "total": len(split["labels"]),
                "training_matches": sum(k in train for k in keys(split)),
            }
            for name, split in [
                ("stroke_validation", strokes["validation"]),
                ("stroke_test", strokes["test"]),
                ("scan_validation", data["scan_validation"]),
                ("scan_test", data["scan_test"]),
                ("human_validation", data["human_validation"]),
                ("personal_check", data["personal_check"]),
            ]
        }

    before = overlaps()
    removed = separate_training_rasters(data, strokes)
    after = overlaps()
    assert all(row["training_matches"] == 0 for row in after.values())
    result = {
        "before": before,
        "after": after,
        "removed": removed,
        "historical_warm_start_note": "Deleting training rows does not erase previous warm-start exposure to identical rasters; report writer-separated tests with this limitation.",
    }
    save_json(ROOT / "raster_overlap_audit.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
