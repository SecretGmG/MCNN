"""Exact integer dense binary inference for a raw policy/value checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..builder import Network
from ..folded import binary_stages
from .frontier import Evaluation


class RawPolicyValue:
    """Model adapter; caching accelerates software only, never its runtime budget."""

    def __init__(self, network: Network | str | Path, features, *, key=None):
        graph = Network.load(network) if isinstance(network, (str, Path)) else network
        if graph.metadata.get("readout") != "raw":
            raise ValueError("policy/value adapter requires an explicitly raw readout")
        stages = binary_stages(graph)
        required = (
            "policy_outputs",
            "value_index",
            "output_score_scale",
            "value_offset",
        )
        missing = [name for name in required if name not in graph.metadata]
        if missing:
            raise ValueError(f"missing policy/value metadata: {', '.join(missing)}")
        self.graph = graph
        self.features = features
        self.key = key
        self.cache = {}
        self.unique_inferences = 0
        self.actions = graph.metadata["policy_outputs"]
        self.value_index = graph.metadata["value_index"]
        self.scale = graph.metadata["output_score_scale"]
        self.value_offset = graph.metadata["value_offset"]
        self.value_gain = graph.metadata.get("value_gain", 1.0)
        if not np.isfinite(self.value_gain) or self.value_gain <= 0:
            raise ValueError("value_gain must be positive and finite")
        width = len(stages[-1][0].weights)
        if type(self.actions) is not int or not 1 <= self.actions <= width:
            raise ValueError("policy_outputs must fit the raw output width")
        if (
            type(self.value_index) is not int
            or not self.actions <= self.value_index < width
        ):
            raise ValueError("value_index must fit the raw output width")
        if (
            not np.isfinite(self.scale)
            or self.scale <= 0
            or not np.isfinite(self.value_offset)
        ):
            raise ValueError("raw scale must be positive and value offset finite")
        self.value_bounds = graph.metadata.get("value_bounds")
        if self.value_bounds is not None and (
            not isinstance(self.value_bounds, (list, tuple))
            or len(self.value_bounds) != 2
            or not all(np.isfinite(x) for x in self.value_bounds)
            or self.value_bounds[0] >= self.value_bounds[1]
        ):
            raise ValueError("value_bounds must be an increasing finite pair")
        self.stages = [
            (
                np.asarray(a.weights, dtype=np.float64),
                np.asarray(a.bias, dtype=np.float64),
                np.asarray(t.thresholds, dtype=np.float64),
            )
            for a, t in stages
        ]

    def predict(self, features):
        if len(features) == 0:
            return []
        values = np.asarray(features, dtype=np.float64)
        if (
            values.ndim != 2
            or values.shape[1] != self.graph.input.width
            or not np.isfinite(values).all()
            or not ((values == 0) | (values == 1)).all()
        ):
            raise ValueError("raw binary models require correctly sized 0/1 inputs")
        for i, (weight, bias, thresholds) in enumerate(self.stages):
            raw = values @ weight.T + bias
            values = (
                np.maximum(raw, 0)
                if i == len(self.stages) - 1
                else (raw[..., None] > thresholds).sum(-1)
            )
        values = values / self.scale
        return [
            Evaluation(
                tuple(row[: self.actions].tolist()),
                self.decode_value(row[self.value_index]),
            )
            for row in values
        ]

    def decode_value(self, raw):
        value = float((raw - self.value_offset) / self.value_gain)
        if self.value_bounds is not None:
            value = max(self.value_bounds[0], min(self.value_bounds[1], value))
        return value

    def evaluate(self, states):
        if self.key is None:
            self.unique_inferences += len(states)
            return self.predict([self.features(state) for state in states])
        missing = {}
        for state in states:
            key = self.key(state)
            if key not in self.cache:
                missing[key] = state
        if missing:
            values = self.predict([self.features(state) for state in missing.values()])
            self.cache.update(zip(missing, values, strict=True))
            self.unique_inferences += len(missing)
        return [self.cache[self.key(state)] for state in states]


class MaxQValue:
    """Evaluate leaves with max legal, explicitly calibrated move-value outputs.

    This is invalid for arbitrary policy logits. The checkpoint must provide
    q_gain and q_offset in the same normalized raw-score units as policy.
    """

    def __init__(self, game, model: RawPolicyValue):
        self.game, self.model = game, model
        metadata = model.graph.metadata
        self.gain = metadata.get("q_gain")
        self.offset = metadata.get("q_offset")
        if self.gain is None or not np.isfinite(self.gain) or self.gain <= 0:
            raise ValueError("max-Q readout requires positive finite q_gain")
        if self.offset is None or not np.isfinite(self.offset):
            raise ValueError("max-Q readout requires finite q_offset")

    def evaluate(self, states):
        predictions = self.model.evaluate(states)
        results = []
        for state, prediction in zip(states, predictions, strict=True):
            value = self.game.terminal_value(state)
            if value is None:
                value = max(
                    (prediction.policy[m] - self.offset) / self.gain
                    for m in self.game.legal_moves(state)
                )
                if self.model.value_bounds is not None:
                    low, high = self.model.value_bounds
                    value = max(low, min(high, value))
            results.append(Evaluation(prediction.policy, value))
        return results
