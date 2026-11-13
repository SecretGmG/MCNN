import pytest
import torch

from mcnn_letters.input_processing import (
    binarize,
    center_ink,
    fit_ink,
    reduce_views,
    translate,
    view_scores,
)
from mcnn_letters.packed import PackedConfig, PackedNetwork


def test_translation_zero_pads_and_never_wraps():
    x = torch.zeros(1, 1, 4, 4)
    x[0, 0, 1, 0] = 1
    assert translate(x, 0, -1).sum() == 0
    assert translate(x, 1, 2)[0, 0, 2, 2] == 1
    assert translate(x, 0, 4).sum() == 0
    assert torch.equal(translate(x, 0, 0), x)


def test_sum_preserves_wide_integer_scores_and_uses_per_class_max():
    scores = torch.tensor([[[4095, 4094]] * 5], dtype=torch.int16)
    assert reduce_views(scores, "sum").tolist() == [[20475, 20470]]
    assert reduce_views(scores, "max").tolist() == [[4095, 4094]]
    with pytest.raises(ValueError):
        reduce_views(scores, "vote")


def test_glyph_helpers_keep_blank_and_binary_and_preserve_aspect_ratio():
    x = torch.zeros(2, 1, 20, 16)
    x[1, 0, 4:16, 6:9] = 1
    assert not center_ink(x)[0].any()
    fitted = fit_ink(x)
    assert fitted.shape == (2, 1, 14, 14)
    pos = torch.nonzero(fitted[1, 0])
    assert (pos.amax(0) - pos.amin(0) + 1).tolist() == [10, 2]
    assert ((fitted == 0) | (fitted == 1)).all()
    for method in ("threshold", "hysteresis"):
        binary = binarize(x, method=method)
        assert not binary[0].any()
        assert ((binary == 0) | (binary == 1)).all()
    with pytest.raises(ValueError):
        fit_ink(x, box=15)


def test_view_scores_match_five_independent_exact_binary_passes():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    model = PackedNetwork(
        PackedConfig("views", image=(4, 4), hidden=((4, 2),), classes=3)
    ).compile()
    x = torch.randint(2, (3, 1, 4, 4))
    views = view_scores(model, x, batch_size=2)
    expected = torch.stack(
        [
            model(translate(x, dy, dx))
            for dy, dx in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))
        ],
        1,
    )
    assert torch.equal(views, expected)
