"""Original pen trajectories rendered with the collection UI's binary brush."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Glyph:
    source: str
    writer: str
    key: str
    label: str
    strokes: list
    official_test: bool


def load_uji(path):
    glyphs = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("WORD "):
            _, label, key = line.split()
            writer = key.rsplit("-", 1)[0]
            glyphs.append(
                Glyph(
                    "uji", writer, key + "_" + label, label, [], key.startswith("tst")
                )
            )
        elif line.strip().startswith("POINTS "):
            values = list(map(int, line.split("#")[1].split()))
            glyphs[-1].strokes.append(np.array(values).reshape(-1, 2).astype(float))
    return glyphs


def load_pen(path, test=False):
    # gzip also decodes the archive's original Unix compress (.Z) streams.
    text = subprocess.check_output(["gzip", "-dc", str(path)]).decode()
    glyphs = []
    current = None
    down = False
    for line in text.splitlines():
        if line.startswith(".SEGMENT"):
            label = re.search(r'"(\d)"', line)[1]
            current = Glyph("pen", "", "", label, [], test)
            glyphs.append(current)
        elif line.startswith(".COMMENT"):
            _, label, writer, number = line.split()
            current.writer = ("test_" if test else "train_") + writer
            current.key = current.writer + "_" + number
        elif line.startswith(".PEN_DOWN"):
            current.strokes.append([])
            down = True
        elif line.startswith(".PEN_UP"):
            down = False
        elif down and line.strip() and not line.startswith("."):
            x, y = map(float, line.split()[:2])
            current.strokes[-1].append((x, -y))  # PenDigits y points upwards.
    for glyph in glyphs:
        glyph.strokes = [np.array(s) for s in glyph.strokes if s]
    return glyphs


def line_cells(a, b):
    """Bresenham, including endpoints, as in web/index.html strokeCells."""
    x, y = map(int, a)
    end_x, end_y = map(int, b)
    dx, dy = abs(end_x - x), -abs(end_y - y)
    sx, sy = (1 if x < end_x else -1), (1 if y < end_y else -1)
    error = dx + dy
    while True:
        yield x, y
        if x == end_x and y == end_y:
            break
        twice = 2 * error
        if twice >= dy:
            error += dy
            x += sx
        if twice <= dx:
            error += dx
            y += sy


def render(glyph, *, width=1, extent=9, offset=(0, 0), aspect=1.0):
    """Fit a trajectory; preserve pen lifts; stamp actual 1/2-cell square brushes.

    Offset is subpixel before rounding. Any clipped sample is rejected instead
    of silently cropping a stroke. Aspect only changes x, not stroke topology.
    """
    if width not in (1, 2) or not glyph.strokes:
        raise ValueError("one- or two-pixel strokes required")
    points = np.concatenate(glyph.strokes)
    lower, upper = points.min(0), points.max(0)
    span = (upper - lower) * [aspect, 1]
    scale = extent / max(float(span.max()), 1)
    center = (lower + upper) / 2
    image = np.zeros((12, 12), dtype=np.uint8)
    for stroke in glyph.strokes:
        cells = np.rint(
            (stroke - center) * [aspect, 1] * scale
            + (11 - width + 1) / 2
            + np.array(offset)
        ).astype(int)
        if (cells < 0).any() or (cells > 12 - width).any():
            raise ValueError("stroke would be cropped")
        for a, b in zip(cells, np.concatenate((cells[1:], cells[-1:]))):
            for x, y in line_cells(a, b):
                image[y : y + width, x : x + width] = 1
    return image
