"""Check that saved integer inference matches training and folded bounds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from data import read
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.builder import Network
from mcnn_neural.folded_training import FoldedNetwork
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.sharpening import SharpenedNetwork


def audit(root: Path):
    torch.set_num_threads(1)
    valid = read(root / "data.npz", 1)
    results = {}
    for folder in sorted((root / "models").iterdir()):
        graph = Network.load(folder / "network.json")
        settings = json.loads((folder / "settings.json").read_text())
        sizes = (32, *settings["hidden"], 20)
        layout = plan_stack(sizes, output_max=1)
        model = SharpenedNetwork(
            layout, carry_width=32 if settings["carry"] else 0, raw_output=True
        )
        model.load_state_dict(
            torch.load(
                folder / "training_state.pt", map_location="cpu", weights_only=True
            )
        )
        model.eval()
        with torch.no_grad():
            expected = model(valid["x"]).numpy()
        adapter = RawPolicyValue(graph, lambda state: state)
        actual = adapter.predict(valid["x"].numpy())
        policy = np.asarray([p.policy for p in actual])
        values = np.asarray([p.value for p in actual])
        policy_error = float(np.max(np.abs(policy - expected[:, :17])))
        value_error = float(
            np.max(np.abs(values - (expected[:, 17] - adapter.value_offset)))
        )
        assert policy_error < 1e-10 and value_error < 1e-10
        FoldedNetwork(layout).initialize_from(graph)
        weights = [
            w for affine in graph.modules[::2] for row in affine.weights for w in row
        ]
        assert min(weights) >= -15 and max(weights) <= 15
        head = graph.modules[-2]
        lower = min(
            b + sum(min(w, 0) for w in row)
            for row, b in zip(head.weights, head.bias, strict=True)
        )
        assert lower >= 0
        results[folder.name] = {
            "sizes": sizes,
            "max_policy_error": policy_error,
            "max_value_error": value_error,
            "validation_inputs_checked": len(valid["x"]),
            "folded_parameter_bounds": "passed",
            "weight_range": [min(weights), max(weights)],
            "dense_weight_shelves": len(weights),
            "provable_raw_head_lower_bound": lower,
            "checkpoint_sha256": hashlib.sha256(
                (folder / "network.json").read_bytes()
            ).hexdigest(),
        }
    (root / "verification.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    audit(Path(__file__).parent)
