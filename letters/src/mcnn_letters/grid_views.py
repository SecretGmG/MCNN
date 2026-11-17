"""Non-clipping glyph variants grouped by drawing prompt."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

import numpy as np
import torch

from .pixel_data import deduplicate, hashes, human_pixels

SHIFT_LIMIT = 2


def translations(bitmap):
    ys, xs = np.nonzero(bitmap)
    height, width = bitmap.shape
    vertical = range(max(-int(ys.min()), -SHIFT_LIMIT), min(height - 1 - int(ys.max()), SHIFT_LIMIT) + 1)
    horizontal = range(max(-int(xs.min()), -SHIFT_LIMIT), min(width - 1 - int(xs.max()), SHIFT_LIMIT) + 1)
    for dy, dx in product(vertical, horizontal):
        shifted = np.zeros_like(bitmap)
        shifted[ys + dy, xs + dx] = 1
        yield shifted


def _topology(bitmap):
    """Count 8-connected ink components and enclosed 4-connected gaps."""

    def components(mask, directions):
        remaining = set(zip(*np.nonzero(mask)))
        count = 0
        while remaining:
            pending = [remaining.pop()]
            count += 1
            while pending:
                y, x = pending.pop()
                for dy, dx in directions:
                    neighbor = y + dy, x + dx
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        pending.append(neighbor)
        return count

    four = ((0, -1), (0, 1), (-1, 0), (1, 0))
    eight = tuple((dy, dx) for dy, dx in product((-1, 0, 1), repeat=2) if dy or dx)
    return components(bitmap, eight), components(~np.pad(bitmap.astype(bool), 1), four) - 1


def shape_variants(bitmap):
    """Try one-cell size and slant changes that preserve stroke connectivity and holes."""
    ys, xs = np.nonzero(bitmap)
    top, bottom = int(ys.min()), int(ys.max()) + 1
    left, right = int(xs.min()), int(xs.max()) + 1
    height, width = bottom - top, right - left
    canvas_h, canvas_w = bitmap.shape
    source = bitmap[top:bottom, left:right]
    candidates = []
    for dh, dw in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        h, w = height + dh, width + dw
        if 1 <= h <= canvas_h and 1 <= w <= canvas_w:
            y = min(max(top - dh // 2, 0), canvas_h - h)
            x = min(max(left - dw // 2, 0), canvas_w - w)
            rows = np.floor((np.arange(h) + .5) * height / h).astype(int)
            columns = np.floor((np.arange(w) + .5) * width / w).astype(int)
            candidate = np.zeros_like(bitmap)
            candidate[y:y + h, x:x + w] = source[rows[:, None], columns]
            candidates.append(candidate)
    for direction in (-1, 1):
        shifted_x = xs + np.rint((2 * (ys - top) / max(height - 1, 1) - 1) * direction).astype(int)
        if (shifted_x >= 0).all() and (shifted_x < canvas_w).all():
            candidate = np.zeros_like(bitmap)
            candidate[ys, shifted_x] = 1
            candidates.append(candidate)
    ink = int(bitmap.sum())
    topology = _topology(bitmap)
    seen = {bitmap.tobytes()}
    for candidate in candidates:
        digest = candidate.tobytes()
        if digest in seen or not .7 * ink <= candidate.sum() <= 1.3 * ink:
            continue
        seen.add(digest)
        if _topology(candidate) == topology:
            yield candidate


def _pack(groups):
    counts = torch.tensor([len(group) for group in groups], dtype=torch.long)
    images = torch.from_numpy(np.stack([image for group in groups for image in group]))[:, None]
    return images, counts.cumsum(0) - counts, counts


def prepare_grid_views(answers, reserved, *, focused=False):
    """Build a flat pool and, optionally, a source-indexed pool for sampling."""
    authors = [answer for answer in answers if answer["kind"] == "draw"]
    raw, raw_labels = human_pixels(authors, "train")
    reserved = set(reserved)
    all_originals = set(hashes(raw))
    originals, labels, _ = deduplicate(raw, raw_labels, reserved)
    if len(originals):
        ink = originals.flatten(1).bool().any(1)
        originals, labels = originals[ink], labels[ink]
    bitmaps = originals.numpy()[:, 0]
    positions = [list(translations(bitmap)) for bitmap in bitmaps]
    labels_at_position = labels.repeat_interleave(
        torch.tensor([len(variants) for variants in positions], dtype=torch.long)
    )
    if positions:
        variants = torch.from_numpy(np.stack([v for views in positions for v in views]))[:, None]
        variants, variant_labels, _ = deduplicate(variants, labels_at_position, reserved | all_originals)
        flat = {"images": torch.cat((originals, variants)), "labels": torch.cat((labels, variant_labels))}
    else:
        flat = {"images": originals, "labels": labels}
    if not focused or not len(labels):
        return flat, None

    shapes = []
    all_owners = defaultdict(set)
    for bitmap, label, views in zip(bitmaps, labels.tolist(), positions, strict=True):
        seen = {view.tobytes() for view in views}
        shape_views = {}
        for candidate in shape_variants(bitmap):
            for view in translations(candidate):
                key = view.tobytes()
                if key not in seen:
                    shape_views[key] = view
        varied = list(shape_views.values())
        shapes.append(varied)
        for view in (*views, *varied):
            all_owners[view.tobytes()].add(label)

    original_owners = {bitmap.tobytes(): label for bitmap, label in zip(bitmaps, labels.tolist(), strict=True)}

    def eligible(views, label):
        result = []
        for view in views:
            key = view.tobytes()
            if sha256(key).hexdigest() in reserved:
                continue
            if key in original_owners:
                keep = original_owners[key] == label
            else:
                keep = len(all_owners[key]) == 1
            if keep:
                result.append(view)
        return result

    position_groups, shape_groups = [], []
    for bitmap, label, views, varied in zip(bitmaps, labels.tolist(), positions, shapes, strict=True):
        position_groups.append(eligible(views, label))
        shape_groups.append(eligible(varied, label) or [bitmap])

    train_answers = [answer for answer in authors if answer["role"] == "train" and answer["action"] == "save"]
    prompt_by_hash = {
        digest: (answer.get("session"), answer.get("task", digest).split(":")[0])
        for digest, answer in zip(hashes(raw), train_answers, strict=True)
    }
    prompts = [prompt_by_hash[digest] for digest in hashes(originals)]
    prompt_sizes = Counter(prompts)
    return flat, {
        "originals": originals,
        "labels": labels,
        "positions": _pack(position_groups),
        "shapes": _pack(shape_groups),
        "prompt_weights": torch.tensor([1 / prompt_sizes[prompt] for prompt in prompts]),
    }
