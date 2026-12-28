import torch

from mcnn_letters.hand_drawings import DRAWINGS, load_drawings, load_strokes


def test_drawings_cover_every_class_equally():
    for path in DRAWINGS.glob("t*.txt"):
        images, labels = load_drawings(path.name)
        assert images.shape == (len(labels), 12, 12)
        assert len(set(torch.bincount(labels, minlength=16).tolist())) == 1


def test_the_thick_pen_covers_the_thin_one():
    images, labels = load_strokes("strokes.txt")
    assert images.shape == (len(labels), 2, 12, 12)
    assert set(labels.tolist()) == set(range(16))
    assert (images[:, 1] >= images[:, 0]).all()
