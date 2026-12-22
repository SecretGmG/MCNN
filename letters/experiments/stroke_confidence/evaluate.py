"""One frozen-test comparison, then export a candidate that clears validation gates."""

import argparse
import json

import torch
from common import CLASSES, ROOT, metrics, predict, save_json, sha
from corpus import sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stroke-run", default="stroke")
    parser.add_argument("--selected-run", default="refined")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if (ROOT / "comparison.json").exists():
        raise RuntimeError("test report already frozen")
    chosen = ROOT / args.selected_run / "network.json"
    selection = json.loads((ROOT / args.selected_run / "selection.json").read_text())
    v = selection["validation"]
    gate = (
        v["human_validation"]["correct"] >= 66
        and v["scan_validation"]["accuracy"] >= 0.878
        and v["negative_validation"]["false_accept_rate"] <= 0.10
    )
    save_json(
        ROOT / "test_protocol.json",
        {
            "selected_sha256": sha(chosen),
            "selected_run": args.selected_run,
            "correction": "Cross-source pixel matches removed from all training pools; original comparison retained. Test metrics were not used for checkpoint selection.",
            "selection": selection,
            "validation_gate_passed": gate,
            "test_drives_selection": False,
            "test_splits": [
                "scan_test",
                "stroke_test",
                "negative_test",
                "other_test",
                "personal_check",
            ],
        },
    )
    data = torch.load(ROOT / "frozen.pt", weights_only=True)
    strokes = torch.load(ROOT / "strokes.pt", weights_only=True)
    data["stroke_validation"] = strokes["validation"]
    data["stroke_test"] = strokes["test"]
    data["other_test"] = strokes["other_test"]
    data["other_validation"] = strokes["other_validation"]
    names = (
        "scan_validation",
        "human_validation",
        "stroke_validation",
        "negative_validation",
        "other_validation",
        "scan_test",
        "stroke_test",
        "negative_test",
        "other_test",
        "personal_check",
    )
    results = {}
    for name, path in [
        ("baseline", ROOT / "baseline/network.json"),
        ("stroke_only", ROOT / args.stroke_run / "network.json"),
        ("stroke_rejection", chosen),
    ]:
        report = {}
        for split in names:
            d = data[split]
            scores = predict(path, d["images"])
            report[split] = metrics(scores, d["labels"])
            if split == "negative_test":
                report[split]["families"] = {
                    family: metrics(
                        scores[torch.tensor([f == family for f in d["families"]])],
                        d["labels"][torch.tensor([f == family for f in d["families"]])],
                    )
                    for family in sorted(set(d["families"]))
                }
            if name == "stroke_rejection" and split in ("stroke_test", "other_test"):
                valid = d["labels"] >= 0
                rejected = scores.max(1).values == 0
                report[split]["by_class"] = {
                    c: metrics(scores[d["labels"] == i], d["labels"][d["labels"] == i])
                    for i, c in enumerate(CLASSES)
                    if (d["labels"] == i).any()
                }
                wrong = valid & ((scores.argmax(1) != d["labels"]) | rejected)
                ids = torch.where(wrong if split == "stroke_test" else ~rejected)[0][
                    :48
                ]
                rows = []
                for i in ids.tolist():
                    label = CLASSES[int(d["labels"][i])] if valid[i] else "?"
                    pred = CLASSES[int(scores[i].argmax())] if not rejected[i] else "-"
                    rows.append((label + " > " + pred, d["images"][i, 0].numpy()))
                sheet(rows, ROOT / (split + "_errors.png"))
        report["blank_scores"] = predict(
            path, torch.zeros(1, 1, 12, 12, dtype=torch.uint8)
        )[0].tolist()
        results[name] = report
        print(
            name,
            {
                k: round(d.get("accuracy", d.get("false_accept_rate", 0)), 4)
                for k, d in report.items()
                if isinstance(d, dict)
            },
            flush=True,
        )
    save_json(ROOT / "comparison.json", results)
    if not gate:
        raise RuntimeError("validation gate failed: candidate not deployed")
    from publish import main as publish

    publish()


if __name__ == "__main__":
    main()
