"""Read the deployed Sponge files and replay the two unsigned comparator chains.

Checks serialized constants, score thresholds, permutations and patch coordinates.
This is an arithmetic check. Redstone timing needs a separate Minecraft test.
"""

import json

import nbtlib
import numpy as np
import torch
from evaluate import test_splits

from mcnn_letters.confidence_data import LETTERS, predict, sha


def shelves(file):
    doc = nbtlib.load(file)
    origin = [int(a) for a in doc["Offset"]]
    assert origin == list(map(int, doc["Metadata"]["WorldEdit"]["Offset"]))
    assert origin == [int(doc["Metadata"]["WEOffset" + k]) for k in "XYZ"]
    return {
        tuple(a + int(b) for a, b in zip(origin, be["Pos"])): int(
            be["last_interacted_slot"]
        )
        + 1
        for be in doc["BlockEntities"]
        if "last_interacted_slot" in be
    }


def decode(shelves_by_position, m, pixels):
    """Start from the physical constants. Undo the south-facing placement only."""
    sx, sy, sz = m["first_tower"]
    s = {(z - sz, y - sy, x - sx): v for (x, y, z), v in shelves_by_position.items()}
    # Operand placement follows the comparator-chain check from neural/tests/test_snake.py.
    signals = 1 - np.asarray(pixels, dtype=np.int32)
    for j, rows in enumerate(m["outputs"]):
        step, x0, z = (-1) ** j, m["probes"][j][0][2] - sz, j * m["pitch"]
        v = signals[:, m["orders"][j]]
        width = v.shape[1]
        results = []
        for y in range(len(rows)):
            operands = []
            parity = y % 2
            for bank in (0, 1):
                source = x0 + step * (width - 1 + (bank ^ parity))
                value = s[source, y, z + 6 * bank]
                for i in range(bank, width, 2):
                    x = x0 + step * (i ^ parity)
                    value = value - np.where(v[:, i] == parity, s[x, y, z + 3], 15)
                operands.append(np.maximum(value, 0))
            margin = np.maximum(0, operands[1] - operands[0])
            score = (margin > 0).astype(np.int32)
            if j == len(m["outputs"]) - 1:
                for tx, ty, tz in m["analog_taps"][y][1:]:
                    margin -= s[tz - sz, ty - sy, tx - sx + 2]
                    score += margin > 0
            results.append(score)
        signals = np.stack(results, axis=1)
    return signals


def main():
    torch.set_num_threads(1)
    checkpoint = LETTERS / "models/12x12_digits/network.json"
    images = torch.cat([split["images"] for split in test_splits().values()])
    expected = predict(checkpoint, images).numpy()
    pixels = images.flatten(1).numpy()
    folder = LETTERS / "exports/12x12_digits"
    for option in ("", "_argmax", "_display"):
        path = folder / ("12x12_digits" + option + ".schem")
        patch = folder / "12x12_digits_weights_only.schem"
        m = json.loads(path.with_suffix(".manifest.json").read_text())
        p = json.loads(patch.with_suffix(".manifest.json").read_text())
        assert m["network_sha256"] == p["network_sha256"] == sha(checkpoint)
        # A tower or display has its own layout id but the same walls.
        for key in ("first_tower", "orders", "outputs", "facing", "switch"):
            assert m[key] == p[key], key
        assert m["switch"] == [-13, -25, -6]
        assert [pixel["position"] for pixel in m["input_screen"]["pixels"]] == [
            [-32 + col, 13 - row, -12] for row in range(12) for col in range(12)
        ]
        constants = shelves(path)
        assert constants == shelves(patch)
        # Keep the temporary matrices small even on a laptop.
        for start in range(0, len(images), 4096):
            end = start + 4096
            np.testing.assert_array_equal(
                decode(constants, m, pixels[start:end]), expected[start:end]
            )
        print(
            path.name,
            len(constants),
            "shelves checked,",
            expected.size,
            "integer outputs match",
        )


if __name__ == "__main__":
    main()
