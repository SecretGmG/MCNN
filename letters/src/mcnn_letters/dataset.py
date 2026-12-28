"""Rebuild training from the frozen scan pool and saved human labels."""

import hashlib
import json
from pathlib import Path

import torch

from .curation import CollectionStore
from .grid_views import prepare_grid_views
from .pixel_data import deduplicate, hashes, human_pixels
from .position import translated_views

LETTERS = Path(__file__).resolve().parents[2]


def prepare_grid_drawings(answers, reserved):
    return prepare_grid_views(answers, reserved)[0]


def prepare_current_data(*, include_grid_drawings=False, focused_grid=False, reserve_positions=False):
    data_root = LETTERS / "data/hex12"
    snapshot = torch.load(data_root / "training.pt", weights_only=True)
    provenance = json.loads((data_root / "provenance.json").read_text())
    if (
        hashlib.sha256((data_root / "training.pt").read_bytes()).hexdigest()
        != provenance["training_sha256"]
    ):
        raise ValueError("frozen training snapshot checksum changed")
    validation = torch.load(data_root / "validation.pt", weights_only=True)["scan"]
    test = torch.load(data_root / "test.pt", weights_only=True)
    answers = CollectionStore(LETTERS / "artifacts/hex12-clean/collection").export()["answers"]
    corrections = json.loads((data_root / "relabeled.json").read_text())["labels"]
    for answer in answers:
        answer["label"] = corrections.get(answer["pixel_hash"], answer["label"])
    vx, vy = human_pixels(answers, "validation")
    personal, _ = human_pixels(answers, "personal_check")
    held_out = (
        set(hashes(validation["images"])) | set(hashes(test["images"]))
        | set(hashes(vx)) | set(hashes(personal))
    )
    if reserve_positions:
        for views, _ in translated_views(torch.cat((vx, personal)), limit=11):
            held_out.update(hashes(views))
    reviewed = [answer for answer in answers if answer["kind"] == "review" and answer["action"] != "skip"]
    quarantined = {
        answer["pixel_hash"] for answer in reviewed if answer["action"] in ("ambiguous", "unreadable")
    }
    reserved = held_out | quarantined

    rx, ry = human_pixels(reviewed, "train")
    grid, grid_sources = prepare_grid_views(
        answers, reserved | set(hashes(rx)),
        focused=focused_grid,
    )
    review_images, review_labels, _ = deduplicate(rx, ry, reserved)
    blocked = reserved | set(hashes(grid["images"])) | set(hashes(rx))
    n = provenance["base_scan_rows"]
    scan = snapshot["splits"]["train"]
    eligible = torch.tensor([digest not in blocked for digest in hashes(scan["images"][:n])])
    scan_images, scan_labels = scan["images"][:n][eligible], scan["labels"][:n][eligible]
    x = torch.cat((scan_images, review_images.repeat(20, 1, 1, 1)))
    y = torch.cat((scan_labels, review_labels.repeat(20)))
    if not include_grid_drawings:
        x = torch.cat((x, grid["images"].repeat(20, 1, 1, 1)))
        y = torch.cat((y, grid["labels"].repeat(20)))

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
            "scan_pool": "frozen teacher-screened training rasters",
            "human_labels": "saved drawings and blind review labels",
        },
    }
    if reserve_positions:
        result["reserved_pixels"] = reserved
    if include_grid_drawings:
        result["splits"]["grid"] = grid
    if grid_sources is not None:
        result["grid_sources"] = grid_sources
        result["splits"]["training_scan"] = {"images": scan_images, "labels": scan_labels}
        result["splits"]["training_review"] = {"images": review_images, "labels": review_labels}

    fingerprint = hashlib.sha256(
        json.dumps(answers, sort_keys=True).encode()
        + provenance["training_sha256"].encode()
        + (b"continuous-v2-grid" if include_grid_drawings else b"continuous-v2")
        + (b"-prompt-balanced-shape-views" if focused_grid else b"")
        + (b"-reserve-human-positions" if reserve_positions else b"")
        + (data_root / "validation.pt").read_bytes()
        + (data_root / "test.pt").read_bytes()
    ).hexdigest()
    return result, {"scan": validation, "human": {"images": vx, "labels": vy}}, fingerprint
