import torch

from mcnn_letters.pixel_data import hashes
from mcnn_letters.position import (
    mean_source_accuracy,
    sample_translations,
    shifted_split,
)


def test_sampled_translations_preserve_ink_and_respect_reserved_pixels():
    original = torch.zeros(1, 1, 4, 4, dtype=torch.uint8)
    original[0, 0, 2, 1:3] = 1
    inputs = original.repeat(40, 1, 1, 1)
    views = sample_translations(
        inputs, torch.Generator().manual_seed(17), limit=3, fraction=1,
    )
    assert len(torch.unique(views.flatten(1), dim=0)) > 3
    assert (views.sum((1, 2, 3)) == 2).all()

    reserved = set(hashes(views)) - set(hashes(original))
    safe = sample_translations(
        inputs, torch.Generator().manual_seed(17), limit=3, fraction=1, reserved=reserved,
    )
    assert torch.equal(safe, inputs)


def test_shifted_validation_omits_known_bitmaps_and_weights_sources_equally():
    images = torch.zeros(2, 1, 3, 3, dtype=torch.uint8)
    images[0, 0, 1, 1] = 1
    images[1, 0, 1] = 1
    known = torch.zeros_like(images[:1])
    known[0, 0, 0, 0] = 1
    seen = set(hashes(known))
    result = shifted_split({"images": images, "labels": torch.tensor([3, 8])}, seen, limit=1)
    assert result["source"].bincount().tolist() == [7, 2]
    assert not seen.intersection(hashes(result["images"]))
    assert mean_source_accuracy(result["labels"] == 3, result["source"], 2) == 0.5
