"""Verify hard integer inference, raw value calibration and split isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from data import canonical_keys, prepare
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.builder import Network
from mcnn_neural.folded_training import FoldedNetwork
from mcnn_neural.search.go import Go
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.sharpening import SharpenedNetwork
from teacher import DEFAULT_MODEL


def audit(root):
    torch.set_num_threads(1)
    train, valid, _ = prepare()
    inputs = valid["x"][:1024]
    source_keys = set()
    # Retained old held-outs are not model training; inspect actual filtered tensors.
    source_keys.update(map(int, canonical_keys(train["x"].numpy())))
    records = {
        name: json.loads((root / f"{name}_roots.json").read_text())
        for name in ("validation", "test")
    }
    game = Go()
    root_keys = {
        name: {
            int(
                canonical_keys(
                    np.asarray(
                        [game.features(game.replay(row["moves"]))], dtype=np.uint8
                    )
                )[0]
            )
            for row in rows
        }
        for name, rows in records.items()
    }
    assert not source_keys & root_keys["validation"]
    assert not source_keys & root_keys["test"]
    assert not root_keys["validation"] & root_keys["test"]
    old_valid_keys = set(map(int, canonical_keys(valid["x"].numpy())))
    assert not old_valid_keys & root_keys["test"]
    report = {
        "training_rows": len(train["x"]),
        "training_root_overlap": 0,
        "validation_test_root_overlap": 0,
        "checkpoint_validation_test_overlap": 0,
        "teacher_sha256": hashlib.sha256(DEFAULT_MODEL.read_bytes()).hexdigest(),
        "models": {},
    }
    for folder in sorted((root / "models").iterdir()):
        graph = Network.load(folder / "network.json")
        settings = json.loads((folder / "settings.json").read_text())
        layout = plan_stack((52, *settings["hidden"], 28), output_max=1)
        model = SharpenedNetwork(
            layout, carry_width=52 if settings["carry"] else 0, raw_output=True
        )
        model.load_state_dict(
            torch.load(
                folder / "training_state.pt", map_location="cpu", weights_only=True
            )
        )
        model.eval()
        with torch.no_grad():
            expected = model(inputs).numpy()
        adapter = RawPolicyValue(graph, lambda state: state)
        result = adapter.predict(inputs.numpy())
        policy = np.asarray([p.policy for p in result])
        value = np.asarray([p.value for p in result])
        expected_value = np.clip(
            (expected[:, 26] - adapter.value_offset) / adapter.value_gain, -1, 1
        )
        a = float(np.abs(policy - expected[:, :26]).max())
        b = float(np.abs(value - expected_value).max())
        assert a < 1e-10 and b < 1e-10
        FoldedNetwork(layout).initialize_from(graph)
        weights = [
            w for layer in graph.modules[::2] for row in layer.weights for w in row
        ]
        assert -15 <= min(weights) <= max(weights) <= 15
        head = graph.modules[-2]
        assert all(
            bias + sum(min(w, 0) for w in row) >= 0
            for row, bias in zip(head.weights, head.bias, strict=True)
        )
        report["models"][folder.name] = {
            "max_policy_error": a,
            "max_value_error": b,
            "checked_inputs": len(inputs),
            "folded_bounds": "passed",
            "weight_range": [min(weights), max(weights)],
            "dense_weight_shelves": len(weights),
            "checkpoint_sha256": hashlib.sha256(
                (folder / "network.json").read_bytes()
            ).hexdigest(),
        }
    (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit(Path(__file__).parent)
