"""Grayscale-to-binary training images with connected, controlled-width strokes.

Geometry acts on grayscale first. Stroke skeletons are extracted at source
resolution and max-projected to the target grid: adjacent source pixels remain
adjacent after downsampling, unlike independently thresholded block averages.
Integer output shifts happen last and are bounded by the actual ink extent.
"""

from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

from .input_processing import translate


@dataclass(frozen=True)
class DiscretizationConfig:
    shape: tuple[int, int] = (14, 14)
    method: str = "hybrid"
    source_threshold: float = 0.35
    coverage_threshold: float = 0.75
    max_shift: int = 1
    rotation_degrees: float = 5.0
    scale_jitter: float = 0.05
    subpixel_jitter: float = 0.35

    def __post_init__(self):
        if self.method not in ("coverage", "skeleton", "hybrid"):
            raise ValueError("Unknown discretization method")
        if min(self.shape) < 2 or self.max_shift < 0:
            raise ValueError("Invalid shape or translation range")
        if not 0 < self.source_threshold < 1 or not 0 < self.coverage_threshold < 1:
            raise ValueError("Thresholds must be between zero and one")
        if (
            not 0 <= self.rotation_degrees <= 15
            or not 0 <= self.scale_jitter <= 0.2
            or not 0 <= self.subpixel_jitter <= 0.5
        ):
            raise ValueError("Excessive geometry augmentation")

    def to_dict(self):
        return asdict(self)


def _thinning_tables(device):
    """Eight-neighbor Guo–Hall rules encoded as two 256-entry lookup tables."""
    codes = torch.arange(256, device=device)
    n = [((codes >> i) & 1).bool() for i in range(8)]
    connectivity = torch.stack(
        [(~n[j]) & (n[(j + 1) % 8] | n[(j + 2) % 8]) for j in (0, 2, 4, 6)]
    ).sum(0)
    n1 = torch.stack([n[j] | n[(j + 1) % 8] for j in (7, 1, 3, 5)]).sum(0)
    n2 = torch.stack([n[j] | n[j + 1] for j in (0, 2, 4, 6)]).sum(0)
    neighbors = torch.minimum(n1, n2)
    eligible = (connectivity == 1) & (neighbors >= 2) & (neighbors <= 3)
    keep0 = (n[4] | n[5] | ~n[7]) & n[6]
    keep1 = (n[0] | n[1] | ~n[3]) & n[2]
    return torch.stack((eligible & ~keep0, eligible & ~keep1))


def thin_binary(images):
    """Batched Guo–Hall thinning, preserving tiny components and endpoints.

    A convolution encodes all eight neighbors exactly into one byte. Lookup
    tables avoid repeatedly constructing large neighbor-count tensors.
    """
    ink = images.bool().clone()
    tables = _thinning_tables(images.device)
    kernel = torch.tensor(
        [[128, 1, 2], [64, 0, 4], [32, 16, 8]],
        device=images.device,
        dtype=torch.float32,
    )[None, None]
    for _ in range(max(images.shape[-2:])):
        previous = ink.clone()
        for phase in (0, 1):
            code = F.conv2d(ink.float(), kernel, padding=1).long()
            ink = ink & ~tables[phase][code]
        if torch.equal(previous, ink):
            break
    return ink


def grayscale_geometry(images, config, generator):
    """Bilinear geometry before quantization; no nearest-neighbor binary rotation."""
    batch, _, height, width = images.shape
    random = torch.rand((batch, 4), generator=generator, device=images.device) * 2 - 1
    angle = random[:, 0] * config.rotation_degrees * torch.pi / 180
    scale = 1 + random[:, 1] * config.scale_jitter
    matrix = images.new_zeros(batch, 2, 3)
    matrix[:, 0, 0] = angle.cos() / scale
    matrix[:, 0, 1] = -angle.sin() / scale
    matrix[:, 1, 0] = angle.sin() / scale
    matrix[:, 1, 1] = angle.cos() / scale
    matrix[:, 0, 2] = random[:, 2] * config.subpixel_jitter * 2 / config.shape[1]
    matrix[:, 1, 2] = random[:, 3] * config.subpixel_jitter * 2 / config.shape[0]
    grid = F.affine_grid(matrix, (batch, 1, height, width), align_corners=False)
    transformed = F.grid_sample(
        images, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    # Reject transforms that clip foreground. Retry is unnecessary: the original
    # is a safe deterministic fallback, and integer shifts still supply variety.
    strong = transformed > config.source_threshold
    clipped = (
        strong[..., 0, :].any((1, 2))
        | strong[..., -1, :].any((1, 2))
        | strong[..., :, 0].any((1, 2))
        | strong[..., :, -1].any((1, 2))
    )
    return torch.where(clipped[:, None, None, None], images, transformed)


def safe_shifts(images, dy, dx):
    """Clamp requested integer shifts so every foreground pixel survives."""
    result = torch.zeros_like(images)
    actual = torch.zeros((len(images), 2), dtype=torch.long)
    h, w = images.shape[-2:]
    for i, image in enumerate(images):
        pos = torch.nonzero(image[0])
        if not len(pos):
            continue
        top, left = pos.amin(0).tolist()
        bottom, right = pos.amax(0).tolist()
        sy = max(-top, min(h - 1 - bottom, int(dy[i])))
        sx = max(-left, min(w - 1 - right, int(dx[i])))
        result[i] = translate(image, sy, sx)
        actual[i] = torch.tensor((sy, sx))
    return result, actual


def discretize(images, config=DiscretizationConfig(), generator=None, augment=False):
    """Return binary NCHW pixels and applied (dy, dx); never infer from labels."""
    if (
        images.ndim != 4
        or images.shape[1] != 1
        or not torch.isfinite(images).all()
        or (images < 0).any()
        or (images > 1).any()
    ):
        raise ValueError("Expected finite grayscale NCHW images in [0,1]")
    if images.shape[-2] < config.shape[0] or images.shape[-1] < config.shape[1]:
        raise ValueError("Source resolution must be at least the target resolution")
    values = images.float()
    if augment:
        if generator is None:
            raise ValueError("Training augmentation requires an explicit generator")
        values = grayscale_geometry(values, config, generator)
    coverage = F.interpolate(values, size=config.shape, mode="area")
    if config.method == "coverage":
        binary = coverage > config.coverage_threshold
    else:
        source = thin_binary(values > config.source_threshold)
        projected = F.adaptive_max_pool2d(source.float(), config.shape) > 0
        projected = thin_binary(projected)
        binary = (
            projected
            if config.method == "skeleton"
            else projected | (coverage > config.coverage_threshold)
        )
    if augment:
        shifts = torch.randint(
            -config.max_shift,
            config.max_shift + 1,
            (len(binary), 2),
            generator=generator,
        )
        return safe_shifts(binary.byte(), shifts[:, 0], shifts[:, 1])
    return binary.byte(), torch.zeros((len(binary), 2), dtype=torch.long)
