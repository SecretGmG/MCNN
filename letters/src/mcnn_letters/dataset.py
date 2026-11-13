"""Current teacher-screened 12px data; source snapshots and user records stay separate."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .curation import CollectionStore
from .packed.training import load_teacher
from .pixel_data import deduplicate, hashes, human_pixels
from .raster_teacher import RasterCandidate, rasterize

LETTERS = Path(__file__).resolve().parents[2]


def prepare_current_data():
    data_root = LETTERS / "data/hex12"
    snapshot = torch.load(data_root / "training.pt", weights_only=True)
    provenance = json.loads((data_root / "provenance.json").read_text())
    if (
        hashlib.sha256((data_root / "training.pt").read_bytes()).hexdigest()
        != provenance["training_sha256"]
    ):
        raise ValueError("frozen training snapshot checksum changed")
    validation = torch.load(data_root / "validation.pt", weights_only=True)["scan"]
    answers = CollectionStore(LETTERS / "artifacts/hex12-clean/collection").export()[
        "answers"
    ]
    teachers = [load_teacher(LETTERS / f"teachers/teacher-{i}.pt")[0] for i in (0, 1)]
    reserved = set(hashes(validation["images"]))
    for role in ("validation", "personal_check"):
        reserved.update(hashes(human_pixels(answers, role)[0]))
    human_x, human_y = human_pixels(answers, "train")
    # Authored drawings use teacher 0; reviews retain source-held-out judging.
    fold_data = torch.load(LETTERS / "teachers/source-folds.pt", weights_only=True)
    fold_by_id = dict(
        zip(fold_data["source_ids"].tolist(), fold_data["folds"].tolist(), strict=True)
    )
    rows = [
        a
        for a in answers
        if a["kind"] == "draw" and a["action"] == "save" and a["role"] == "train"
    ] + [a for a in answers if a["kind"] == "review" and a["action"] == "label"]
    folds = torch.tensor(
        [
            fold_by_id.get(a.get("source_id"), 0) if a["kind"] == "review" else 0
            for a in rows
        ]
    )
    variants = []
    labels = []
    with torch.no_grad():
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                moved = rasterize(human_x.float(), RasterCandidate(0.4, dy, dx))
                views = (
                    moved,
                    F.max_pool2d(F.pad(moved.float(), (0, 1, 0, 0)), (1, 2), 1).byte(),
                )
                for view in views:
                    keep = torch.zeros(len(view), dtype=torch.bool)
                    for fold, teacher in enumerate(teachers):
                        ids = torch.where(folds == fold)[0]
                        if len(ids):
                            keep[ids] = teacher(view[ids]).argmax(1) == human_y[ids]
                    variants.append(view[keep])
                    labels.append(human_y[keep])
        vx, vy = human_pixels(answers, "validation")
        if len(vy):
            keep = teachers[0](vx).argmax(1) == vy
            vx, vy = vx[keep], vy[keep]
    hx, hy, _ = deduplicate(torch.cat(variants), torch.cat(labels), reserved)
    n = provenance["base_scan_rows"]
    scan = snapshot["splits"]["train"]
    blocked = (
        reserved
        | set(hashes(human_x))
        | {
            a["pixel_hash"]
            for a in answers
            if a["kind"] == "review" and a["action"] in ("ambiguous", "unreadable")
        }
    )
    eligible = torch.tensor([h not in blocked for h in hashes(scan["images"][:n])])
    x = torch.cat((scan["images"][:n][eligible], hx.repeat(20, 1, 1, 1)))
    y = torch.cat((scan["labels"][:n][eligible], hy.repeat(20)))
    repeat = round(len(validation["labels"]) / (4 * len(vy))) if len(vy) else 0
    valid = {
        "images": torch.cat((validation["images"], vx.repeat(repeat, 1, 1, 1))),
        "labels": torch.cat((validation["labels"], vy.repeat(repeat))),
    }
    result = {
        "format": "mcnn.letters.data.v1",
        "classes": snapshot["classes"],
        "splits": {"train": {"images": x, "labels": y}, "validation": valid},
        "provenance": {
            "teacher_agreed": True,
            "personal_check": "hashes protected; not used for training/selection",
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(answers, sort_keys=True).encode()
        + provenance["training_sha256"].encode()
        + b"current-data-v1"
        + b"".join(
            hashlib.sha256((LETTERS / f"teachers/teacher-{i}.pt").read_bytes()).digest()
            for i in (0, 1)
        )
    ).hexdigest()
    return (
        result,
        {"scan": validation, "human": {"images": vx, "labels": vy}},
        fingerprint,
    )
