"""Quantized training backend; hardware composition lives in mcnn_neural.builder."""

from .model import CompiledNetwork, PackedConfig, PackedNetwork, preprocess


def load_model(path):
    return CompiledNetwork.load(path)


__all__ = [
    "PackedConfig",
    "PackedNetwork",
    "CompiledNetwork",
    "load_model",
    "preprocess",
]
