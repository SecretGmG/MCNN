"""Training-only teacher and simple, exact low-resolution raster candidates."""

from dataclasses import dataclass

import torch
from torch import nn

from .input_processing import translate


@dataclass(frozen=True)
class RasterCandidate:
    threshold: float
    dy: int = 0
    dx: int = 0


def rasterize(coverage, candidate):
    """Threshold once at target resolution, then translate without clipping ink."""
    if coverage.ndim != 4 or coverage.shape[1] != 1:
        raise ValueError("Expected grayscale coverage in NCHW format")
    if not 0 < candidate.threshold < 1:
        raise ValueError("Threshold must lie between zero and one")
    original = (coverage > candidate.threshold).byte()
    moved = translate(original, candidate.dy, candidate.dx)
    intact = moved.sum((1, 2, 3)) == original.sum((1, 2, 3))
    return torch.where(intact[:, None, None, None], moved, original)


class RasterTeacher(nn.Module):
    def __init__(self, classes=16, shape=(12, 12)):
        super().__init__()
        self.shape = tuple(shape)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * (shape[0] // 4) * (shape[1] // 4), 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, classes),
        )

    def forward(self, pixels):
        if tuple(pixels.shape[1:]) != (1, *self.shape):
            raise ValueError("Teacher must see the actual target-resolution image")
        if not ((pixels == 0) | (pixels == 1)).all():
            raise ValueError("Teacher screening requires actual binary inputs")
        return self.head(self.features(pixels.float()))


def agreed(logits, labels, minimum_probability=0.8):
    """Agreement is a screening proxy, not a human-recognizability guarantee."""
    if not 0 <= minimum_probability <= 1:
        raise ValueError("Invalid confidence floor")
    probabilities = logits.softmax(1)
    confidence, prediction = probabilities.max(1)
    return (
        (prediction == labels) & (confidence >= minimum_probability),
        confidence,
        prediction,
    )


def stratified_folds(labels, seed=121206):
    generator = torch.Generator().manual_seed(seed)
    folds = torch.empty(len(labels), dtype=torch.long)
    for c in labels.unique():
        ids = torch.where(labels == c)[0]
        ids = ids[torch.randperm(len(ids), generator=generator)]
        folds[ids] = torch.arange(len(ids)) % 2
    return folds
