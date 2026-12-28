"""Score both frozen networks with the exact integer inference path. No training."""

import argparse
from pathlib import Path

import torch

from mcnn_letters.confidence_data import (
    LETTERS,
    ROOT,
    metrics,
    negatives,
    predict,
    save_json,
    sha,
)
from mcnn_letters.hand_drawings import load_drawings

PARENT = LETTERS / "experiments/hex12_hand/parent/network.json"


def test_splits():
    # The optional private snapshot contains the personal drawings. The public
    # split and deterministic controls are identical to its scan and noise sets.
    scan = torch.load(
        LETTERS / "data/hex12/test.pt", map_location="cpu", weights_only=True
    )
    noise, _ = negatives(1024, 20261326)
    strokes = torch.load(ROOT / "strokes.pt", map_location="cpu", weights_only=True)
    grid = torch.load(
        LETTERS / "data/hex12/grid_supplement.pt", map_location="cpu", weights_only=True
    )
    images, labels = load_drawings("test.txt")
    splits = dict(
        hand={"images": images[:, None], "labels": labels},
        scan=scan,
        stroke=strokes["test"],
        grid=grid["splits"]["test"],
        noise={
            "images": noise,
            "labels": torch.full((len(noise),), -1, dtype=torch.long),
        },
        other=strokes["other_test"],
    )
    snapshot = ROOT / "frozen.pt"
    if snapshot.is_file():
        personal = torch.load(snapshot, map_location="cpu", weights_only=True)[
            "personal_check"
        ]
        if len(personal["labels"]):
            splits["personal"] = personal
    return splits


def main(candidate, report, parent):
    torch.set_num_threads(1)
    splits = test_splits()
    out = {}
    for label, model in [
        ("parent", parent),
        ("candidate", candidate),
    ]:
        result = {"sha256": sha(model)}
        for name, split in splits.items():
            scores = predict(model, split["images"])
            y = split["labels"]
            stats = metrics(scores, y)
            if "positive" in stats:
                stats["tied"] = int(
                    (
                        (scores.max(1).values > 0)
                        & ((scores == scores.max(1, keepdim=True).values).sum(1) > 1)
                    ).sum()
                )
            result[name] = stats
            print(
                label,
                name,
                stats.get("correct", stats["accepted"]),
                stats["total"],
                stats.get("strict"),
                stats.get("tied"),
            )
        out[label] = result
    save_json(report, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--parent", type=Path, default=PARENT)
    args = parser.parse_args()
    main(args.candidate, args.report, args.parent)
