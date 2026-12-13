"""Serve a folded classifier using the exact exported integer network."""

import torch
from mcnn_neural import Network
from mcnn_neural.folded import binary_stages

from .input_processing import RasterInput


class FoldedClassifier:
    def __init__(self, path, runtime_seconds):
        self.network = Network.load(path)
        self.stages = binary_stages(self.network)
        metadata = self.network.metadata
        self.config = RasterInput(
            tuple(metadata["image"]),
            metadata.get("input_threshold", 0.25),
            metadata.get("input_resize", "adaptive"),
        )
        height, width = self.config.image
        self.classes = metadata["classes"]
        if height * width != self.network.input.width:
            raise ValueError("image size does not match folded input width")
        if len(self.classes) != self.network.signals[-1].width:
            raise ValueError("class count does not match folded outputs")
        self.runtime_seconds = runtime_seconds
        self.parameters = [
            tuple(
                torch.tensor(values, dtype=torch.int64)
                for values in (affine.weights, affine.bias, activation.thresholds)
            )
            for affine, activation in self.stages
        ]

    def __call__(self, images, mode="exact"):
        if mode not in ("exact", "accelerated"):
            raise ValueError("unknown inference mode")
        if tuple(images.shape[1:]) != (1, *self.config.image):
            raise ValueError("physical input shape mismatch")
        if not ((images == 0) | (images == 1)).all():
            raise ValueError("binary inputs required")
        values = images.long().flatten(1)
        for weights, bias, thresholds in self.parameters:
            scores = values @ weights.T + bias
            values = (scores.unsqueeze(-1) > thresholds).sum(-1)
        return values

    def describe(self):
        stages = []
        for i, (affine, activation) in enumerate(self.stages):
            width, inputs = len(affine.weights), len(affine.weights[0])
            maximum = len(activation.thresholds[0])
            stages.append(
                {
                    "kind": "Class scores"
                    if i == len(self.stages) - 1
                    else "Binary dense",
                    "detail": f"{inputs} → {width}",
                    "output": str(width),
                    "bits": maximum.bit_length(),
                    "output_max": maximum,
                }
            )
        weights = [
            w for affine, _ in self.stages for row in affine.weights for w in row
        ]
        return {
            "classes": self.classes,
            "image": list(self.config.image),
            "architecture": stages,
            "logical_weights": len(weights),
            "physical_weight_entries": len(weights),
            "nonzero_weights": sum(w != 0 for w in weights),
            "runtime_seconds": self.runtime_seconds,
            "runtime_note": "From the first scheduled network input to the analog outputs, excluding the screen.",
            "decision_seconds": 0.0,
            "weight_bits": max(abs(w) for w in weights).bit_length() + 1,
            "score_bits": stages[-1]["bits"],
            "score_max": stages[-1]["output_max"],
            "hidden_binary": True,
            "confidence_outputs": bool(
                self.network.metadata.get("confidence_outputs", False)
            ),
            "activation_bits": [stage["bits"] for stage in stages[:-1]],
            "input_threshold": self.config.input_threshold,
        }
