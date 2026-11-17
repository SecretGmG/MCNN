"""Rank training rasters for blind review without exposing predictions or labels."""

import json
import threading

import torch

from .pixel_data import hashes

PAGE_SIZE = 2048


class ReviewPool:
    def __init__(self, data_root, existing, model, teachers):
        train = torch.load(data_root / "training.pt", weights_only=True)["splits"]["train"]
        count = json.loads((data_root / "provenance.json").read_text())["base_scan_rows"]
        validation = torch.load(data_root / "validation.pt", weights_only=True)["scan"]
        test = torch.load(data_root / "test.pt", weights_only=True)
        self.reserved = set(hashes(validation["images"])) | set(hashes(test["images"]))
        self.existing = existing
        old_images = torch.tensor([row["pixels"] for row in existing], dtype=torch.uint8)
        old_labels = torch.tensor(["0123456789ABCDEF".index(row["label"]) for row in existing], dtype=torch.long)
        self.images = torch.cat((old_images.reshape(-1, 1, 12, 12), train["images"][:count]))
        self.labels = torch.cat((old_labels, train["labels"][:count]))
        order = torch.randperm(count, generator=torch.Generator().manual_seed(12))
        self.indices = torch.cat((torch.arange(len(existing)), order + len(existing)))
        self.model, self.teachers = model, teachers
        self.pages = {}
        self.lock = threading.Lock()

    def __call__(self, source):
        for start in range(0, len(self.indices), PAGE_SIZE):
            key = source, start
            with self.lock:
                if key not in self.pages:
                    self.pages[key] = self.rank(source, self.indices[start : start + PAGE_SIZE])
                rows = self.pages[key]
            yield from rows

    @torch.no_grad()
    def rank(self, source, ids):
        images = self.images[ids]
        if source == "model":
            scores = self.model(images).float()
        else:
            scores = sum(
                torch.cat([teacher(batch).softmax(1) for batch in images.split(128)])
                for teacher in self.teachers
            ) / len(self.teachers)
        confidence = scores.topk(2, dim=1).values
        margin = (confidence[:, 0] - confidence[:, 1]).tolist()
        agrees = (scores.argmax(1) == self.labels[ids]).tolist()
        rows = []
        for i in sorted(range(len(ids)), key=lambda i: (agrees[i], margin[i])):
            index = int(ids[i])
            digest = hashes(images[i : i + 1])[0]
            if digest in self.reserved:
                continue
            source_row = self.existing[index] if index < len(self.existing) else {}
            rows.append({
                "id": source_row.get("id", f"scan-{index - len(self.existing)}"),
                "source_id": source_row.get("source_id"),
                "pixel_hash": digest,
                "pixels": images[i, 0].tolist(),
            })
        return rows
