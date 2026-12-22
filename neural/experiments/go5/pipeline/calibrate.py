"""Enforce the known raw-area value range after selecting integer weights."""

from pathlib import Path

from mcnn_neural.builder import Network


def calibrate(root):
    for path in sorted((root / "models").glob("*/network.json")):
        graph = Network.load(path)
        graph.metadata["value_bounds"] = [-1, 1]
        graph.metadata["value_calibration"] = (
            "Known raw area is bounded to -25..25; policy unchanged."
        )
        graph.save(path)


if __name__ == "__main__":
    calibrate(Path(__file__).parent)
