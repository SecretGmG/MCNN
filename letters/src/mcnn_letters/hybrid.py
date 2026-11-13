"""Exact inference for a binary feature layer followed by a native ternary head."""

from dataclasses import dataclass

import torch
from mcnn_neural import BinaryAffine, MonotonicActivation, Network, Ternary

from .packed import preprocess


@dataclass(frozen=True)
class HybridInput:
    image: tuple[int, int]
    input_threshold: float
    input_resize: str
    score_step: float = 1.0

    def preprocess(self, images):
        return preprocess(images, self.image, self.input_threshold, self.input_resize)


class HybridClassifier:
    def __init__(self, graph):
        if len(graph.modules) != 3:
            raise ValueError("expected one binary feature layer and one ternary head")
        affine, activation, head = graph.modules
        if (
            not isinstance(affine, BinaryAffine)
            or not isinstance(activation, MonotonicActivation)
            or not isinstance(head, Ternary)
            or graph.signals[2].maximum != 1
            or len(head.network.layers) != 1
        ):
            raise ValueError("expected binary hidden activations and one ternary layer")
        metadata = graph.metadata
        self.classes = metadata["classes"]
        self.config = HybridInput(
            tuple(metadata["image"]),
            metadata["input_threshold"],
            metadata.get("input_resize", "adaptive"),
        )
        height, width = self.config.image
        if height * width != graph.input.width:
            raise ValueError("image size does not match hybrid input width")
        self.head = head.network
        if len(self.classes) != self.head.layers[0].active_output_size:
            raise ValueError("class count does not match active ternary outputs")
        self.weight = torch.tensor(affine.weights, dtype=torch.int64)
        self.bias = torch.tensor(affine.bias, dtype=torch.int64)
        self.thresholds = torch.tensor(
            activation.thresholds, dtype=torch.int64
        ).flatten()

    @torch.no_grad()
    def __call__(self, images, mode="exact"):
        if mode not in ("exact", "accelerated"):
            raise ValueError("hybrid inference only supports exact integer scores")
        if tuple(images.shape[1:]) != (1, *self.config.image):
            raise ValueError("physical input shape mismatch")
        if not ((images == 0) | (images == 1)).all():
            raise ValueError("binary inputs required")
        raw = images.long().flatten(1) @ self.weight.T + self.bias
        hidden = (raw > self.thresholds).float()
        return self.head(hidden, mode="exact")[:, : len(self.classes)].long()

    def describe(self):
        hidden, pixels = self.weight.shape
        outputs = len(self.classes)
        layer = self.head.layers[0]
        binary_seconds = (pixels + 8) / 10
        ternary_seconds = self.head.timing(
            include_input_handoff=True, include_output_handoff=True
        )["first_result_seconds"]
        score_max = layer.activation_steps
        return {
            "classes": self.classes,
            "image": list(self.config.image),
            "architecture": [
                {
                    "kind": "Binary dense",
                    "detail": f"{pixels} → {hidden}",
                    "output": str(hidden),
                    "bits": 1,
                    "output_max": 1,
                    "seconds": binary_seconds,
                },
                {
                    "kind": "Ternary class scores",
                    "detail": f"{hidden} → {outputs}",
                    "output": str(outputs),
                    "bits": score_max.bit_length(),
                    "output_max": score_max,
                    "seconds": ternary_seconds,
                },
            ],
            "logical_weights": self.weight.numel() + hidden * outputs,
            "physical_weight_entries": int(self.weight.count_nonzero())
            + int(layer.discrete_weight().count_nonzero()),
            "runtime_seconds": binary_seconds + ternary_seconds + 2.0,
            "decision_seconds": 2.0,
            "weight_bits": 4,
            "weight_description": "4-bit binary weights · ternary head weights",
            "score_bits": score_max.bit_length(),
            "score_max": score_max,
            "hidden_binary": True,
            "activation_bits": [1],
            "input_threshold": self.config.input_threshold,
        }


def load_hybrid(path):
    return HybridClassifier(Network.load(path))
