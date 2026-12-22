"""Writer-disjoint corpus, rendered directly to the collection brush grid."""

import collections

import numpy as np
import torch
from common import CLASSES, ROOT, save_json, sha
from PIL import Image, ImageDraw

from mcnn_letters.strokes import load_pen, load_uji, render


def sheet(rows, path):
    cols = 16
    image = Image.new(
        "RGB", (cols * 86, ((len(rows) + cols - 1) // cols) * 108), "white"
    )
    draw = ImageDraw.Draw(image)
    for i, (label, pixels) in enumerate(rows):
        x, y = (i % cols) * 86, (i // cols) * 108
        tile = (
            Image.fromarray((255 - pixels * 255).astype("uint8"))
            .resize((72, 72), Image.Resampling.NEAREST)
            .convert("RGB")
        )
        image.paste(tile, (x + 5, y + 23))
        draw.text((x + 4, y + 3), label, fill="black")
    image.save(path)


def main():
    torch.set_num_threads(1)
    if (ROOT / "strokes.pt").exists():
        raise RuntimeError("corpus already frozen")
    source = ROOT / "sources"
    glyphs = load_uji(source / "uji/ujipenchars2.txt")
    glyphs += load_pen(source / "pendigits/pendigits-orig.tra.Z")
    glyphs += load_pen(source / "pendigits/pendigits-orig.tes.Z", test=True)
    writers = {
        source: sorted(
            {g.writer for g in glyphs if g.source == source and not g.official_test}
        )
        for source in ("uji", "pen")
    }
    rng = np.random.default_rng(781)
    valid = {
        source: set(rng.choice(rows, max(1, len(rows) // 5), replace=False))
        for source, rows in writers.items()
    }
    splits = {
        k: {"images": [], "labels": [], "groups": []}
        for k in (
            "train",
            "validation",
            "test",
            "other_train",
            "other_validation",
            "other_test",
        )
    }
    seen = collections.defaultdict(set)
    counts = collections.Counter()
    examples = []
    other_examples = []
    manifest = []
    # Explicitly exclude visual aliases O/I/S/Z/G and lowercase counterparts.
    other = set("HKMNTVWXY")
    for g in glyphs:
        if g.label not in CLASSES and not (g.source == "uji" and g.label in other):
            continue
        role = (
            "test"
            if g.official_test
            else ("validation" if g.writer in valid[g.source] else "train")
        )
        split = role if g.label in CLASSES else "other_" + role
        manifest.append(
            {
                "source": g.source,
                "writer": g.writer,
                "key": g.key,
                "label": g.label,
                "split": split,
            }
        )
        n = 12 if role == "train" else 4
        for v in range(n):
            width = 1 + v % 2
            extent = 9 if v < 2 else float(rng.uniform(7.5, 9.5 if width == 1 else 8.5))
            offset = (0, 0) if v < 2 else tuple(rng.uniform(-0.65, 0.65, 2))
            try:
                pixels = render(
                    g,
                    width=width,
                    extent=extent,
                    offset=offset,
                    aspect=1 if v < 2 else float(rng.uniform(0.85, 1.15)),
                )
            except ValueError:
                continue
            key = pixels.tobytes()
            if key in seen[split]:
                continue
            seen[split].add(key)
            splits[split]["images"].append(pixels)
            splits[split]["labels"].append(
                CLASSES.index(g.label) if g.label in CLASSES else -1
            )
            splits[split]["groups"].append(g.source + ":" + g.key)
            counts[split] += 1
        if g.source == "uji" and g.key.endswith("-01_" + g.label):
            if (
                g.label in CLASSES
                and sum(label.startswith(g.label + " ") for label, _ in examples) < 4
            ):
                for w in (1, 2):
                    examples.append(
                        (
                            g.label + " " + g.writer + " w" + str(w),
                            render(g, width=w, extent=8.5),
                        )
                    )
            elif g.label in other and len(other_examples) < 64:
                other_examples.append(
                    (g.label + " " + g.writer, render(g, width=1, extent=9))
                )
    # Remove exact raster leakage from training into either held-out set.
    heldout = (
        seen["validation"]
        | seen["test"]
        | seen["other_validation"]
        | seen["other_test"]
    )
    removed = 0
    for role in ("train", "other_train"):
        d = splits[role]
        keep = [i for i, x in enumerate(d["images"]) if x.tobytes() not in heldout]
        removed += len(d["images"]) - len(keep)
        for key in d:
            d[key] = [d[key][i] for i in keep]
    for role, d in splits.items():
        d["images"] = torch.tensor(np.stack(d["images"]))[:, None]
        d["labels"] = torch.tensor(d["labels"], dtype=torch.long)
    torch.save(splits, ROOT / "strokes.pt")
    save_json(
        ROOT / "writer_split.json",
        {
            "validation_writers": {k: sorted(v) for k, v in valid.items()},
            "glyphs": manifest,
            "sizes": {k: len(v["labels"]) for k, v in splits.items()},
            "raster_duplicates_removed": removed,
            "sha256": sha(ROOT / "strokes.pt"),
            "rendering": "Bresenham; UI square width 1/2; pen lifts preserved; no cropped strokes",
            "negative_letters": sorted(other),
        },
    )
    sheet(examples, ROOT / "stroke_examples.png")
    sheet(other_examples, ROOT / "other_examples.png")
    print(
        {k: len(v["labels"]) for k, v in splits.items()},
        "removed leakage",
        removed,
        flush=True,
    )


if __name__ == "__main__":
    main()
