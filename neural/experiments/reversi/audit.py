"""Audit retained datasets, integer inference and folded export constraints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from data import orders
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.builder import Network
from mcnn_neural.folded_training import FoldedNetwork
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.sharpening import SharpenedNetwork


def run(root, *, folder_override=None, sizes=(6, 8)):
    torch.set_num_threads(1)
    report = {}
    for size in sizes:
        folder = folder_override or root / f"{size}x{size}"
        area = size * size
        with np.load(folder / "data.npz") as data:
            x = data["x"]
            splits = data["split"]
            q = data["q"]
            assert np.isin(x, [0, 1]).all()
            assert not (x[:, :area] * x[:, area:]).any()
            assert np.allclose(q.max(1), data["value"])
            keys = []
            for row in x:
                keys.append(
                    min(
                        np.packbits(np.concatenate((row[o], row[o + area]))).tobytes()
                        for o in orders(size)
                    )
                )
            groups = [{keys[i] for i in np.flatnonzero(splits == s)} for s in range(3)]
            assert not any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2)))
            inputs = torch.tensor(x[splits == 1][:512], dtype=torch.int64)
        summary = {
            "positions": len(x),
            "split_overlap": 0,
            "q_value_target_consistency": True,
            "data_sha256": hashlib.sha256(
                (folder / "data.npz").read_bytes()
            ).hexdigest(),
            "models": {},
        }
        for path in sorted((folder / "models").glob("*/network.json")):
            settings = json.loads((path.parent / "settings.json").read_text())
            graph = Network.load(path)
            widths = (2 * area, *settings["hidden"], 4 * ((area + 5) // 4))
            layout = plan_stack(widths, output_max=1)
            training = SharpenedNetwork(
                layout,
                carry_width=2 * area if settings["carry"] and settings["hidden"] else 0,
                raw_output=True,
            )
            training.load_state_dict(
                torch.load(
                    path.parent / "training_state.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            training.eval()
            with torch.no_grad():
                expected = training(inputs).numpy()
            model = RawPolicyValue(graph, lambda x: x)
            actual = model.predict(inputs.numpy())
            policy = np.array([p.policy for p in actual])
            value = np.array([p.value for p in actual])
            p_error = float(np.abs(policy - expected[:, : area + 1]).max())
            v_error = float(
                np.abs(
                    value
                    - np.clip(
                        (expected[:, area + 1] - model.value_offset) / model.value_gain,
                        *model.value_bounds,
                    )
                ).max()
            )
            assert p_error < 1e-10 and v_error < 1e-10
            FoldedNetwork(layout).initialize_from(graph)
            weights = [
                w for layer in graph.modules[::2] for row in layer.weights for w in row
            ]
            assert min(weights) >= -15 and max(weights) <= 15
            head = graph.modules[-2]
            assert all(
                b + sum(min(w, 0) for w in row) >= 0
                for row, b in zip(head.weights, head.bias, strict=True)
            )
            summary["models"][path.parent.name] = {
                "inputs_checked": len(inputs),
                "max_policy_error": p_error,
                "max_value_error": v_error,
                "folded_bounds": "passed",
                "weights": [min(weights), max(weights)],
                "weight_shelves": len(weights),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        report[str(size)] = summary
    ((folder_override or root) / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--size", type=int, choices=[6, 8], default=6)
    args = parser.parse_args()
    run(
        Path(__file__).resolve().parent,
        folder_override=args.folder,
        sizes=(args.size,) if args.folder else (6, 8),
    )
