"""Render compact dependency-free SVG training summaries."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


COLORS = ("#176b4d", "#b14d32", "#3569a8", "#7863a6")


def points(values: list[float], left: int, top: int, width: int, height: int) -> str:
    low = min(values)
    high = max(values)
    span = max(high - low, 1e-9)
    return " ".join(
        f"{left + index * width / max(len(values) - 1, 1):.1f},"
        f"{top + height - (value - low) / span * height:.1f}"
        for index, value in enumerate(values)
    )


def render(metrics_path: Path, output: Path) -> None:
    metrics = json.loads(metrics_path.read_text())
    history = metrics["history"]
    preferred = (
        ("accuracy", "exact accuracy"),
        ("cross_entropy", "cross entropy"),
        ("teacher_probability_retained", "teacher probability retained"),
        ("quantization", "quantization"),
    )
    series = [
        (key, label, [float(row[key]) for row in history])
        for key, label in preferred
        if key in history[0]
    ]
    width, height = 900, 500
    left, top, chart_width, chart_height = 70, 90, 770, 330
    rows = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f8f7"/>',
        f'<text x="70" y="42" font-family="sans-serif" font-size="24" font-weight="700">{html.escape(metrics["task"])}</text>',
        f'<text x="70" y="66" font-family="sans-serif" font-size="13" fill="#66706a">Exact Minecraft model history; each series independently scaled</text>',
        f'<path d="M{left} {top}V{top + chart_height}H{left + chart_width}" fill="none" stroke="#aeb6b1"/>',
    ]
    for index, (_, label, values) in enumerate(series):
        color = COLORS[index]
        rows.append(
            f'<polyline points="{points(values, left, top, chart_width, chart_height)}" fill="none" stroke="{color}" stroke-width="3"/>'
        )
        legend_x = left + index * 195
        rows.append(f'<rect x="{legend_x}" y="452" width="18" height="4" fill="{color}"/>')
        rows.append(
            f'<text x="{legend_x + 25}" y="458" font-family="sans-serif" font-size="13">{html.escape(label)}</text>'
        )
    rows.append("</svg>")
    output.write_text("\n".join(rows) + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.metrics, args.output or args.metrics.with_name("training.svg"))


if __name__ == "__main__":
    main()
