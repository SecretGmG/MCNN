"""Digits drawn by hand on the 12x12 grid, stored as text or as pen strokes."""

import torch

from mcnn_letters.confidence_data import CLASSES, LETTERS

DRAWINGS = LETTERS / "data/hex12/hand_drawings"


def load_drawings(name):
    """Blocks of "= class" and twelve rows of # and dots."""
    text = (DRAWINGS / name).read_text()
    lines = [line.strip() for line in text.splitlines() if line]
    images, labels = [], []
    for at in range(0, len(lines), 13):
        labels.append(CLASSES.index(lines[at][2]))
        images.append([[int(v == "#") for v in row] for row in lines[at + 1 : at + 13]])
    return torch.tensor(images, dtype=torch.uint8), torch.tensor(labels)


def _line(a, b):
    """The cells the web app fills between two pointer positions."""
    (x, y), (tx, ty) = a, b
    dx, dy = abs(tx - x), -abs(ty - y)
    sx, sy = 1 if x < tx else -1, 1 if y < ty else -1
    error = dx + dy
    while True:
        yield x, y
        if (x, y) == (tx, ty):
            return
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


def load_strokes(name):
    """Lines of "class: x,y x,y / x,y x,y", drawn with the app's two pens.

    Returns images of shape (drawings, 2 pens, 12, 12) and the labels.
    """
    images, labels = [], []
    for line in (DRAWINGS / name).read_text().splitlines():
        label, _, strokes = line.partition(":")
        image = torch.zeros(2, 12, 12, dtype=torch.uint8)
        for stroke in strokes.split("/"):
            points = [tuple(map(int, p.split(","))) for p in stroke.split()]
            for a, b in zip(points, points[1:] or points):
                for x, y in _line(a, b):
                    image[0, y, x] = 1
                    left, top = min(x, 10), min(y, 10)
                    image[1, top : top + 2, left : left + 2] = 1
        images.append(image)
        labels.append(CLASSES.index(label))
    return torch.stack(images), torch.tensor(labels)
