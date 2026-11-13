import pytest
import torch

from mcnn_letters.pixel_data import deduplicate, hashes, human_pixels
from mcnn_letters.raster_teacher import (
    RasterCandidate,
    RasterTeacher,
    agreed,
    rasterize,
    stratified_folds,
)


def test_teacher_requires_the_binary_target_image():
    model = RasterTeacher().eval()
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, 28, 28))
    with pytest.raises(ValueError):
        model(torch.full((1, 1, 12, 12), 0.5))
    assert model(torch.zeros(1, 1, 12, 12)).shape == (1, 16)


def test_thresholds_change_pixels_and_shifts_do_not_clip_ink():
    x = torch.zeros(2, 1, 12, 12)
    x[0, 0, 0, 0] = 0.4
    x[1, 0, 5:7, 5:7] = 0.8
    loose = rasterize(x, RasterCandidate(0.3, -1, 0))
    strict = rasterize(x, RasterCandidate(0.5))
    assert loose[0, 0, 0, 0] == 1 and strict[0].sum() == 0
    assert loose[1, 0, 4:6, 5:7].sum() == 4
    assert ((loose == 0) | (loose == 1)).all()


def test_agreement_uses_prediction_and_confidence_not_source_resolution():
    logits = torch.tensor([[10.0, 0.0], [0.0, 10.0], [0.01, 0.0]])
    keep, confidence, pred = agreed(logits, torch.tensor([0, 0, 0]))
    assert keep.tolist() == [True, False, False]
    assert agreed(logits, torch.tensor([0, 0, 0]), 0)[0].tolist() == [True, False, True]
    with pytest.raises(ValueError):
        agreed(logits, torch.tensor([0, 0, 0]), 2)


def test_fold_assignment_is_stratified_and_parent_stable():
    labels = torch.arange(16).repeat_interleave(9)
    a = stratified_folds(labels)
    b = stratified_folds(labels)
    assert torch.equal(a, b)
    for c in range(16):
        assert sorted(torch.bincount(a[labels == c]).tolist()) == [4, 5]
    parents = torch.tensor([0, 0, 0, 10, 10])
    assert len(a[parents[:3]].unique()) == 1


def test_conflicting_bitmaps_and_reserved_personal_checks_are_excluded():
    images = torch.zeros(4, 1, 12, 12, dtype=torch.uint8)
    images[2, 0, 4, 4] = 1
    images[3, 0, 5, 5] = 1
    x, y, stats = deduplicate(images, torch.tensor([0, 1, 2, 3]), hashes(images[2:3]))
    assert y.tolist() == [3] and len(x) == 1 and stats["conflicting_bitmaps"] == 1
    pixel = images[2, 0].tolist()
    answers = [
        {
            "kind": "draw",
            "action": "save",
            "role": "personal_check",
            "label": "A",
            "pixels": pixel,
        },
        {
            "kind": "draw",
            "action": "save",
            "role": "train",
            "label": "B",
            "pixels": images[3, 0].tolist(),
        },
        {
            "kind": "review",
            "action": "label",
            "role": "train",
            "label": "C",
            "pixels": pixel,
        },
    ]
    train_x, train_y = human_pixels(answers, "train")
    assert train_y.tolist() == [11, 12]
    x, y, _ = deduplicate(
        train_x, train_y, hashes(human_pixels(answers, "personal_check")[0])
    )
    assert y.tolist() == [11]
