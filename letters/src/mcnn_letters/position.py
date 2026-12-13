"""Uncropped translations for training and validation of binary glyphs."""

import torch

from .pixel_data import hashes


def translation_bounds(images, limit):
    """Return the allowable dy and dx intervals, inclusive, for each glyph."""
    mask = images[:, 0].bool()

    def bounds(occupied):
        size = occupied.shape[1]
        index = torch.arange(size, device=images.device)
        first = torch.where(occupied, index, size).amin(1)
        last = torch.where(occupied, index, -1).amax(1)
        ink = last >= 0
        return (
            torch.where(ink, -first.clamp(max=limit), 0),
            torch.where(ink, (size - 1 - last).clamp(max=limit), 0),
        )

    return (*bounds(mask.any(2)), *bounds(mask.any(1)))


def translate_batch(images, dy, dx):
    """Translate each NCHW raster by its own offset with zero padding."""
    height, width = images.shape[-2:]
    y = torch.arange(height, device=images.device)[None, :, None] - dy[:, None, None]
    x = torch.arange(width, device=images.device)[None, None, :] - dx[:, None, None]
    index = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
    values = images.flatten(2).gather(
        2, index.flatten(1)[:, None, :].expand(-1, images.shape[1], -1)
    ).reshape_as(images)
    in_bounds = (0 <= y) & (y < height) & (0 <= x) & (x < width)
    return values.masked_fill(~in_bounds[:, None], 0)


def sample_translations(images, generator, *, limit, fraction, reserved=()):
    """Sample uniformly from each glyph's legal offsets and keep reserved rasters out."""
    if not len(images) or not fraction or not limit:
        return images
    dy_min, dy_max, dx_min, dx_max = translation_bounds(images, limit)

    def sample(low, high):
        draw = torch.rand(len(images), generator=generator, device=images.device)
        return (draw * (high - low + 1)).long() + low

    dy, dx = sample(dy_min, dy_max), sample(dx_min, dx_max)
    move = torch.rand(len(images), generator=generator, device=images.device) < fraction
    shifted = translate_batch(images, dy * move, dx * move)
    if reserved:
        allowed = torch.tensor(
            [key not in reserved for key in hashes(shifted)], device=images.device
        )
        shifted = torch.where(allowed[:, None, None, None], shifted, images)
    return shifted


def translated_views(images, limit):
    """Yield nonzero-offset batches and their source indices, without cropping."""
    dy_min, dy_max, dx_min, dx_max = translation_bounds(images, limit)
    for dy in range(-limit, limit + 1):
        within_rows = (dy_min <= dy) & (dy <= dy_max)
        for dx in range(-limit, limit + 1):
            if dy == dx == 0:
                continue
            within = within_rows & (dx_min <= dx) & (dx <= dx_max)
            source = within.nonzero().flatten()
            if len(source):
                views = translate_batch(
                    images[source], torch.full_like(source, dy), torch.full_like(source, dx)
                )
                yield views, source


def shifted_split(split, seen, *, limit=2):
    """Build translated validation views and omit any pixels already used for training."""
    batches = []
    owners = []
    for views, indices in translated_views(split["images"], limit):
        keep = torch.tensor([key not in seen for key in hashes(views)])
        batches.append(views[keep])
        owners.append(indices[keep])
    if not batches:
        return {"images": split["images"][:0], "labels": split["labels"][:0],
                "source": torch.empty(0, dtype=torch.long), "sources": len(split["labels"])}
    source = torch.cat(owners)
    return {"images": torch.cat(batches), "labels": split["labels"][source],
            "source": source, "sources": len(split["labels"])}


def mean_source_accuracy(correct, source, count):
    total = torch.bincount(source, minlength=count)
    successes = torch.bincount(source, correct.double(), minlength=count)
    has_views = total > 0
    return float((successes[has_views] / total[has_views]).mean()) if has_views.any() else None
