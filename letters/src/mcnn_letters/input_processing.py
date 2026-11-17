"""Label-free glyph preprocessing and translated-view score reduction.

These are input/output helpers, separate from the physical binary network. They
never modify weights and never wrap pixels around an image boundary.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

CROSS_SHIFTS = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))  # dy, dx


@dataclass(frozen=True)
class RasterInput:
    image: tuple[int, int]
    input_threshold: float
    input_resize: str
    score_step: float = 1.0

    def preprocess(self, images):
        from .packed import preprocess

        return preprocess(images, self.image, self.input_threshold, self.input_resize)


def translate(images, dy, dx):
    """Translate NCHW tensors with zero padding, including shifts beyond bounds."""
    h, w = images.shape[-2:]
    result = torch.zeros_like(images)
    if abs(dy) < h and abs(dx) < w:
        result[..., max(dy, 0) : min(h, h + dy), max(dx, 0) : min(w, w + dx)] = images[
            ..., max(-dy, 0) : min(h, h - dy), max(-dx, 0) : min(w, w - dx)
        ]
    return result


def reduce_views(scores, reduction="sum"):
    """Reduce [batch, view, class] integer scores without narrowing their range."""
    if reduction == "sum":
        return scores.long().sum(1)
    if reduction == "max":
        return scores.amax(1)
    if reduction == "original":
        return scores[:, 0]
    raise ValueError("Unknown view reduction")


@torch.no_grad()
def view_scores(model, images, shifts=CROSS_SHIFTS, batch_size=256, mode="accelerated"):
    """Return [batch, view, class] for a fixed classifier and zero-padded views."""
    return torch.stack(
        [
            torch.cat(
                [
                    model(translate(images[i : i + batch_size], dy, dx), mode=mode)
                    for i in range(0, len(images), batch_size)
                ]
            )
            for dy, dx in shifts
        ],
        1,
    )


def center_ink(images):
    """Integer translation of ink centroid to grid center; do not change scale."""
    h, w = images.shape[-2:]
    yy = torch.arange(h, device=images.device)[:, None]
    xx = torch.arange(w, device=images.device)[None, :]
    result = []
    for image in images:
        ink = image[0].float()
        mass = ink.sum()
        if mass == 0:
            result.append(image)
            continue
        dy = int(torch.round((h - 1) / 2 - (ink * yy).sum() / mass))
        dx = int(torch.round((w - 1) / 2 - (ink * xx).sum() / mass))
        result.append(translate(image, dy, dx))
    return torch.stack(result)


def fit_ink(images, shape=(14, 14), box=10, threshold=0.35):
    """Crop ink, fit its aspect ratio into a centered box, then binarize once."""
    if not 0 < box <= min(shape):
        raise ValueError("Ink box must fit inside the image")
    result = images.new_zeros((len(images), 1, *shape), dtype=torch.float32)
    for i, image in enumerate(images):
        positions = torch.nonzero(image[0] > 0.1)
        if not len(positions):
            continue
        top, left = positions.amin(0).tolist()
        bottom, right = (positions.amax(0) + 1).tolist()
        h, w = bottom - top, right - left
        size = (max(1, round(h * box / max(h, w))), max(1, round(w * box / max(h, w))))
        patch = F.interpolate(
            image[None, :, top:bottom, left:right].float(), size=size, mode="area"
        )[0]
        y, x = (shape[0] - size[0]) // 2, (shape[1] - size[1]) // 2
        result[i, :, y : y + size[0], x : x + size[1]] = patch > threshold
    return result


def binarize(images, shape=(14, 14), method="threshold", threshold=0.35):
    """Downsample grayscale coverage before thresholding or stroke hysteresis.

    Hysteresis keeps weak-coverage pixels only when connected to a strong core.
    All results are binary, including intermediate iterations.
    """
    coverage = F.interpolate(images.float(), size=shape, mode="area")
    if method == "threshold":
        return (coverage > threshold).float()
    if method != "hysteresis":
        raise ValueError("Unknown binarization method")
    weak, strong = coverage > 0.2, coverage > 0.55
    for _ in range(max(shape)):
        grown = (F.max_pool2d(strong.float(), 3, stride=1, padding=1) > 0) & weak
        if torch.equal(grown, strong):
            break
        strong = grown
    return strong.float()
