"""Generate and freeze direct-grid teaching families and a user regression case."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mcnn_letters.confidence_data import CLASSES, LETTERS, ROOT, save_json, sha
from mcnn_letters.grid_supplement import clear_loop_example, draw, translations

sys.path.insert(0, str(LETTERS / "experiments/stroke_confidence"))
from corpus import sheet


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(87133)
    target = LETTERS / "data/hex12/grid_supplement.pt"
    if target.exists():
        raise RuntimeError("supplement already frozen")
    splits = {
        role: {"images": [], "labels": [], "groups": []}
        for role in ("train", "validation", "test")
    }
    preview = []
    for style in range(4):
        role = ("train", "train", "validation", "test")[style]
        for label in CLASSES:
            count = (120 if label in "8B" else 40) if role == "train" else 20
            for variant in range(count):
                width = 1 + variant % 2
                try:
                    image = draw(label, style, rng, width)
                except ValueError:
                    continue
                if not clear_loop_example(image, label):
                    continue
                if not any(
                    name == label + " s" + str(style) + " w" + str(width)
                    for name, _ in preview
                ):
                    preview.append(
                        (label + " s" + str(style) + " w" + str(width), image)
                    )
                rows = translations(image) if role == "train" else [image]
                for pixels in rows:
                    d = splits[role]
                    d["images"].append(pixels)
                    d["labels"].append(CLASSES.index(label))
                    d["groups"].append(label + "_style_" + str(style))
    # The user explicitly identified this drawing as 8. It is training-only.
    screenshot = Path("/tmp/codex-clipboard-474444a6-0f4f-4b59-9b6b-02fd106242f5.png")
    regression_path = LETTERS / "data/hex12/grid_regressions.json"
    if regression_path.exists():
        original = json.loads(regression_path.read_text())["examples"][0]
        sample = np.asarray(original["pixels"], dtype=np.uint8)
        screenshot_hash = original.get("source_sha256")
    else:
        image = np.asarray(Image.open(screenshot).convert("RGB"))
        sample = np.array(
            [
                [
                    int(
                        image[
                            round(92 + (y + 0.5) * 19.15), round(32 + (x + 0.5) * 19.15)
                        ].mean()
                        < 100
                    )
                    for x in range(12)
                ]
                for y in range(12)
            ],
            dtype=np.uint8,
        )
        screenshot_hash = sha(screenshot)
    for pixels in translations(sample):
        splits["train"]["images"].append(pixels)
        splits["train"]["labels"].append(8)
        splits["train"]["groups"].append("user_reported_8")
    preview.append(("user 8 (train)", sample))
    # Drop ambiguous exact rasters instead of assigning whichever label comes first.
    owners = {}
    for d in splits.values():
        for x, y in zip(d["images"], d["labels"]):
            owners.setdefault(x.tobytes(), set()).add(y)
    conflicts = {k for k, v in owners.items() if len(v) > 1}
    heldout = {
        x.tobytes() for role in ("validation", "test") for x in splits[role]["images"]
    }
    for role, d in splits.items():
        seen = set()
        ids = []
        for i, x in enumerate(d["images"]):
            key = x.tobytes()
            if key in conflicts or key in seen or (role == "train" and key in heldout):
                continue
            seen.add(key)
            ids.append(i)
        splits[role] = {
            "images": torch.tensor(np.stack([d["images"][i] for i in ids]))[:, None],
            "labels": torch.tensor([d["labels"][i] for i in ids]),
            "groups": [d["groups"][i] for i in ids],
        }
    data = {
        "format": "mcnn.grid_supplement.v1",
        "classes": list(CLASSES),
        "splits": splits,
        "regression": {
            "images": torch.tensor(sample)[None, None],
            "labels": torch.tensor([8]),
        },
    }
    torch.save(data, target)
    if not regression_path.exists():
        save_json(
            LETTERS / "data/hex12/grid_regressions.json",
            {
                "examples": [
                    {
                        "label": "8",
                        "source": "user_reported_screenshot",
                        "source_sha256": sha(screenshot),
                        "pixels": sample.tolist(),
                    }
                ]
            },
        )
    out = ROOT / "grid_targeted"
    out.mkdir(exist_ok=True)
    sheet(preview, out / "supplement_examples.png")
    save_json(
        out / "data_manifest.json",
        {
            "path": str(target),
            "sha256": sha(target),
            "source": "explicit procedural grid polylines plus user-reported 8",
            "screenshot_sha256": screenshot_hash,
            "training_styles": [0, 1],
            "validation_styles": [2],
            "test_styles": [3],
            "synthetic_challenge_not_real_world_accuracy": True,
            "conflicting_rasters_removed": len(conflicts),
            "sizes": {k: len(d["labels"]) for k, d in splits.items()},
            "reported_8": sample.tolist(),
        },
    )
    print({k: len(d["labels"]) for k, d in splits.items()}, flush=True)


if __name__ == "__main__":
    main()
