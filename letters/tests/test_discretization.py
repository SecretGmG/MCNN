from dataclasses import replace

import pytest
import torch

from mcnn_letters.discretization import (
    DiscretizationConfig,
    discretize,
    safe_shifts,
    thin_binary,
)


def components(array, foreground=True, diagonal=True):
    points = {tuple(p) for p in torch.nonzero(array.bool() == foreground).tolist()}
    count = 0
    while points:
        count += 1
        stack = [points.pop()]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dy == dx == 0) or (not diagonal and abs(dy) + abs(dx) != 1):
                        continue
                    p = (y + dy, x + dx)
                    if p in points:
                        points.remove(p)
                        stack.append(p)
    return count


def test_tiny_component_and_loop_survive_thinning_and_projection():
    tiny = torch.ones(1, 1, 2, 2)
    assert thin_binary(tiny).sum() >= 1
    x = torch.zeros(1, 1, 28, 28)
    x[:, :, 6:22, 6:22] = 1
    x[:, :, 8:20, 8:20] = 0
    for method in ("skeleton", "hybrid"):
        y, _ = discretize(x, DiscretizationConfig(method=method))
        assert components(y[0, 0]) == 1
        assert components(y[0, 0], False, False) == 2  # outside and one enclosed hole
        assert y.sum() < x.sum() / 2


def test_weak_diagonal_stays_continuous_when_area_threshold_would_erase_it():
    x = torch.zeros(1, 1, 28, 28)
    x[0, 0, torch.arange(4, 24), torch.arange(4, 24)] = 0.45
    y, _ = discretize(x, DiscretizationConfig(method="hybrid"))
    assert y.sum() >= 9
    assert components(y[0, 0]) == 1
    assert not (torch.nn.functional.avg_pool2d(x, 2) > 0.35).any()


def test_safe_shifts_preserve_every_ink_pixel_and_do_not_wrap():
    x = torch.zeros(3, 1, 14, 14, dtype=torch.uint8)
    x[0, 0, 0:4, 0:4] = 1
    x[1, 0, 10:14, 10:14] = 1
    y, actual = safe_shifts(x, torch.tensor([-2, 2, 1]), torch.tensor([-2, 2, 1]))
    assert torch.equal(y.sum((1, 2, 3)), x.sum((1, 2, 3)))
    assert actual.tolist() == [[0, 0], [0, 0], [0, 0]]
    y, actual = safe_shifts(x, torch.tensor([1, -1, 0]), torch.tensor([1, -1, 0]))
    assert actual.tolist() == [[1, 1], [-1, -1], [0, 0]]
    assert torch.equal(y.sum((1, 2, 3)), x.sum((1, 2, 3)))


def test_training_geometry_is_reproducible_and_outputs_only_binary_values():
    x = torch.zeros(16, 1, 28, 28)
    x[:, :, 6:22, 12:15] = 0.8
    cfg = DiscretizationConfig()
    first, shifts = discretize(x, cfg, torch.Generator().manual_seed(5), True)
    second, again = discretize(x, cfg, torch.Generator().manual_seed(5), True)
    assert torch.equal(first, second) and torch.equal(shifts, again)
    assert first.shape == (16, 1, 14, 14)
    assert ((first == 0) | (first == 1)).all()
    assert shifts.abs().max() <= 1
    assert (shifts != 0).any()
    blank, _ = discretize(
        torch.zeros_like(x), cfg, torch.Generator().manual_seed(5), True
    )
    assert not blank.any()
    with pytest.raises(ValueError):
        discretize(x, cfg, augment=True)
    with pytest.raises(ValueError):
        discretize(x + 1, cfg)
    with pytest.raises(ValueError):
        replace(cfg, rotation_degrees=45)
