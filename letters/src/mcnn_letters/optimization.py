"""Optional binary-preserving training jitter."""

import torch
from torch.nn import functional as F


def augment(images, generator, max_shift=2, rotation_degrees=8.0):
    """Nearest-neighbor affine jitter keeps inputs strictly binary; never mirror letters."""
    if not max_shift and not rotation_degrees:
        return images
    batch, _, height, width = images.shape
    angles = (
        (torch.rand(batch, generator=generator) * 2 - 1)
        * rotation_degrees
        * (torch.pi / 180)
    )
    shifts = (torch.rand(batch, 2, generator=generator) * 2 - 1) * max_shift
    matrix = torch.zeros(batch, 2, 3)
    matrix[:, 0, 0] = angles.cos()
    matrix[:, 0, 1] = -angles.sin()
    matrix[:, 1, 0] = angles.sin()
    matrix[:, 1, 1] = angles.cos()
    matrix[:, 0, 2] = shifts[:, 0] * 2 / width
    matrix[:, 1, 2] = shifts[:, 1] * 2 / height
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(
        images, grid, mode="nearest", padding_mode="zeros", align_corners=False
    )
