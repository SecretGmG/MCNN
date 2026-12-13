"""Small, interpretable stroke families for native binary-grid handwriting.

These are synthetic teaching examples, not a replacement for human validation.
Style groups are assigned before rendering; keep their translated variants in
that group. All paths use the collection UI's existing brush renderer.
"""

import numpy as np

from .strokes import Glyph, render


def arc(cx, cy, rx, ry, start=0, stop=2 * np.pi, count=33):
    t = np.linspace(start, stop, count)
    return np.column_stack((cx + rx * np.cos(t), cy + ry * np.sin(t)))


def paths(label, style):
    rounded = style % 2
    if label == "0":
        result = [arc(3, 5, 3, 5)]
    elif label == "1":
        result = [[(1, 2), (3, 0), (3, 10)]]
        if rounded:
            result.append([(0, 10), (6, 10)])
    elif label == "2":
        result = [[(0, 2), (1, 0), (4, 0), (6, 2), (6, 3), (0, 10), (6, 10)]]
    elif label == "3":
        if rounded:
            result = [
                arc(2, 2.5, 4, 2.5, -np.pi / 2, np.pi / 2),
                arc(2, 7.5, 4, 2.5, -np.pi / 2, np.pi / 2),
            ]
        else:
            result = [
                [
                    (0, 0),
                    (4, 0),
                    (6, 2),
                    (6, 3),
                    (3, 5),
                    (6, 6),
                    (6, 8),
                    (4, 10),
                    (0, 10),
                ]
            ]
    elif label == "4":
        result = [[(4, 0), (0, 6), (6, 6)], [(4, 0), (4, 10)]]
    elif label == "5":
        result = [[(6, 0), (0, 0), (0, 5), (4, 5), (6, 7), (6, 8), (4, 10), (0, 10)]]
    elif label == "6":
        result = [
            [
                (5, 0),
                (2, 1),
                (0, 4),
                (0, 8),
                (2, 10),
                (4, 10),
                (6, 8),
                (6, 6),
                (4, 5),
                (1, 5),
            ]
        ]
    elif label == "7":
        result = [[(0, 0), (6, 0), (1, 10)]]
    elif label == "8":
        if rounded:
            result = [arc(3, 2.5, 2.7, 2.5), arc(3, 7.5, 3, 2.5)]
        else:
            result = [
                [
                    (2, 0),
                    (4, 0),
                    (6, 1),
                    (6, 3),
                    (4.6, 5),
                    (1.4, 5),
                    (0, 3),
                    (0, 1),
                    (2, 0),
                ],
                [(1.4, 5), (0, 7), (0, 9), (2, 10), (4, 10), (6, 9), (6, 7), (4.6, 5)],
            ]
    elif label == "9":
        result = [
            [
                (6, 5),
                (2, 5),
                (0, 3),
                (0, 1),
                (2, 0),
                (4, 0),
                (6, 2),
                (6, 7),
                (4, 10),
                (1, 10),
            ]
        ]
    elif label == "A":
        result = [[(0, 10), (3, 0), (6, 10)], [(1, 6), (5, 6)]]
    elif label == "B":
        result = [[(0, 0), (0, 10)]]
        if rounded:
            result += [
                np.concatenate(
                    ([[0, 0]], arc(0, 2.5, 5, 2.5, -np.pi / 2, np.pi / 2), [[0, 5]])
                ),
                np.concatenate(
                    ([[0, 5]], arc(0, 7.5, 6, 2.5, -np.pi / 2, np.pi / 2), [[0, 10]])
                ),
            ]
        else:
            result += [
                [(0, 0), (4, 0), (5, 1), (5, 3), (3, 5), (0, 5)],
                [(0, 5), (4, 5), (6, 6), (6, 9), (4, 10), (0, 10)],
            ]
    elif label == "C":
        result = [arc(3, 5, 3, 5, np.pi / 4, 7 * np.pi / 4)]
    elif label == "D":
        result = [[(0, 0), (0, 10)]]
        if rounded:
            result.append(arc(0, 5, 6, 5, -np.pi / 2, np.pi / 2))
        else:
            result.append([(0, 0), (3, 0), (6, 2), (6, 8), (3, 10), (0, 10)])
    elif label == "E":
        result = [[(6, 0), (0, 0), (0, 10), (6, 10)], [(0, 5), (5, 5)]]
    elif label == "F":
        result = [[(6, 0), (0, 0), (0, 10)], [(0, 5), (5, 5)]]
    else:
        raise ValueError("uppercase hexadecimal class required")
    result = [np.asarray(p, dtype=float) for p in result]
    # Separate held-out styles vary lobe balance and stroke slant, not labels.
    if style >= 2:
        for p in result:
            p[:, 0] += (p[:, 1] - 5) * (0.075 if style == 2 else -0.075)
            if label in "8B":
                p[:, 0] *= 1 + 0.08 * np.tanh((p[:, 1] - 5) / 2)
    return result


def draw(label, style, rng, width):
    strokes = paths(label, style)
    angle = rng.uniform(-0.075, 0.075)
    transform = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    for i, p in enumerate(strokes):
        strokes[i] = (p - [3, 5]) @ transform.T
    glyph = Glyph(
        "grid_synthetic", str(style), label + "_" + str(style), label, strokes, False
    )
    return render(
        glyph,
        width=width,
        extent=float(rng.uniform(7.2, 9.3 if width == 1 else 8.5)),
        offset=tuple(rng.uniform(-0.45, 0.45, 2)),
        aspect=float(rng.uniform(0.85, 1.16)),
    )


def translations(image):
    yy, xx = np.where(image)
    for dy in range(-int(yy.min()), 12 - int(yy.max())):
        for dx in range(-int(xx.min()), 12 - int(xx.max())):
            moved = np.zeros_like(image)
            moved[yy + dy, xx + dx] = 1
            yield moved


def clear_loop_example(image, label):
    """Reject ambiguous synthetic 8/B renderings; never filter real user data.

    Thick brushes can fill a lobe or erase the waist. Such generated labels
    would teach the very confusion the supplement is meant to correct.
    """
    if label not in "8B":
        return True
    empty = ~image.astype(bool)
    visited = np.zeros_like(empty)
    holes = []
    for yy, xx in zip(*np.where(empty)):
        if visited[yy, xx]:
            continue
        stack = [(int(yy), int(xx))]
        visited[yy, xx] = True
        count = 0
        border = False
        while stack:
            y, x = stack.pop()
            count += 1
            border |= y in (0, 11) or x in (0, 11)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = y + dy, x + dx
                if 0 <= a < 12 and 0 <= b < 12 and empty[a, b] and not visited[a, b]:
                    visited[a, b] = True
                    stack.append((a, b))
        if not border:
            holes.append(count)
    if len(holes) != 2 or min(holes) < 2:
        return False
    yy, xx = np.where(image)
    low, high = int(yy.min()), int(yy.max())
    profile = np.array([np.where(image[y])[0].min() for y in range(low, high + 1)])
    if label == "B":
        return profile.max() - profile.min() <= 1
    midpoint = len(profile) // 2
    waist = profile[max(0, midpoint - 1) : midpoint + 2]
    outer = min(profile[: max(1, midpoint - 1)].min(), profile[midpoint + 2 :].min())
    return bool((waist >= outer + 1).sum() >= 2)


def regression_pool(path):
    """Training-only, explicitly labelled examples and all uncropped shifts."""
    import json

    import torch

    rows = []
    labels = []
    groups = []
    for i, example in enumerate(json.loads(path.read_text())["examples"]):
        for image in translations(np.array(example["pixels"], dtype=np.uint8)):
            rows.append(image)
            labels.append("0123456789ABCDEF".index(example["label"]))
            groups.append(str(i))
    return {
        "images": torch.tensor(np.stack(rows))[:, None],
        "labels": torch.tensor(labels),
        "groups": groups,
    }
