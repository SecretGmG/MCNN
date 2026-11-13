"""Architectures composed from common components; add a factory to register more."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from .components import BinaryStack, TernaryHead, WindowNetwork


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    output_max: int


REGISTRY: dict[str, tuple[ModelSpec, Callable[[], "Policy"]]] = {}


def register(name, description, output_max=15):
    def decorator(factory):
        if name in REGISTRY:
            raise ValueError(f"duplicate model {name}")
        REGISTRY[name] = (ModelSpec(name, description, output_max), factory)
        return factory

    return decorator


class Policy(nn.Module):
    """Common seven-score interface. No legality/search/tactical wrapper inside."""

    architecture: str
    artifact_format = "mcnn.queuennect4.policy.v1"

    def forward(self, observations, mode="exact"):
        if observations.ndim != 2 or observations.shape[1] != 84:
            raise ValueError("expected [batch, 84] observations")
        if mode not in ("exact", "ste", "relaxed"):
            raise ValueError("unknown inference mode")
        if (
            not torch.isfinite(observations).all()
            or (observations < 0).any()
            or (observations > 1).any()
        ):
            raise ValueError("observations must be finite and in [0, 1]")
        if mode != "relaxed" and not torch.equal(observations, observations.round()):
            raise ValueError("hard inference requires binary observations")
        scores = self.score(observations, mode)
        if scores.shape != (len(observations), 7) or not torch.isfinite(scores).all():
            raise ValueError("policy must return seven finite scores per position")
        if mode == "exact" and not torch.equal(scores, scores.round()):
            raise ValueError("exact policy scores must be integers")
        return scores

    @torch.no_grad()
    def constrain_(self):
        for component in self.modules():
            if isinstance(component, (BinaryStack, TernaryHead)):
                component.constrain_()
        return self

    def physicality(self):
        blocks = {}
        for name, component in self.named_modules():
            if isinstance(component, BinaryStack):
                blocks[name] = component.physicality()
            elif isinstance(component, TernaryHead):
                data = component.core.physicality()
                blocks[name] = {
                    "valid": data["within_accumulator_limit"],
                    "details": data,
                }
        return {"valid": all(b["valid"] for b in blocks.values()), "blocks": blocks}

    def timing(self):
        parts = self.latency_parts()
        return {
            "parts_rt": parts,
            "total_rt": sum(parts.values()),
            "seconds": sum(parts.values()) * 0.1,
            "under_30_seconds": sum(parts.values()) < 300,
            "status": "planning estimate, not hardware measurement",
            "assumptions": "Binary n+8 RT; first conv layer tail 8 RT; convolution 2 RT/window plus pass; parallel branches max; 20 RT decision/interface allowance.",
        }

    def save(self, path, metadata=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": self.artifact_format,
                "architecture": self.architecture,
                "state_dict": self.state_dict(),
                "metadata": metadata or {},
                "timing": self.timing(),
            },
            path,
        )
        return path


def create(name):
    if name not in REGISTRY:
        raise ValueError(f"unknown architecture {name}; available: {list(REGISTRY)}")
    policy = REGISTRY[name][1]()
    policy.architecture = name
    return policy.constrain_()


def load(path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact.get("format") != Policy.artifact_format:
        raise ValueError("unsupported policy checkpoint")
    policy = create(artifact["architecture"])
    policy.load_state_dict(artifact["state_dict"])
    if not policy.physicality()["valid"]:
        raise ValueError("checkpoint violates physical model constraints")
    return policy.eval(), artifact


@register("dense_binary", "84 -> 64 -> 32 -> 7; full-board binary MLP")
class DenseBinary(Policy):
    def __init__(self):
        super().__init__()
        self.head = BinaryStack((84, 64, 32, 7))

    def score(self, x, mode="exact"):
        return self.head(x, mode)

    def latency_parts(self):
        return {"dense": self.head.latency_rt(), "decision": 20}


class StripFront(nn.Module):
    def __init__(self, hidden, outputs, cap):
        super().__init__()
        self.rows = WindowNetwork(2, (2, 7), hidden, outputs, cap)
        self.columns = WindowNetwork(2, (6, 2), hidden, outputs, cap)

    def forward(self, x, mode="exact"):
        images = x.reshape(-1, 2, 6, 7)
        # Location-major: all features for one window stay adjacent.
        return torch.cat(
            [
                block(images, mode).flatten(2).transpose(1, 2).flatten(1)
                for block in (self.rows, self.columns)
            ],
            dim=1,
        )

    def latency_rt(self):
        return max(self.rows.latency_rt(6, 7), self.columns.latency_rt(6, 7))


@register("strip_binary", "Parallel 7x2/6x2 strips -> 88 bits -> 32 -> 7")
class StripBinary(Policy):
    def __init__(self):
        super().__init__()
        self.front = StripFront(32, 8, 1)
        self.head = BinaryStack((88, 32, 7))

    def score(self, x, mode="exact"):
        return self.head(self.front(x, mode), mode)

    def latency_parts(self):
        return {
            "strip_convolution": self.front.latency_rt(),
            "dense": self.head.latency_rt(),
            "decision": 20,
        }


@register(
    "strip_hybrid",
    "Two 0..3 features/window -> 22 values -> dense ternary base-4 scores",
)
class StripHybrid(Policy):
    def __init__(self):
        super().__init__()
        self.front = StripFront(8, 2, 3)
        self.head = TernaryHead(24, 3, (25,), (3,), range(14))

    def score(self, x, mode="exact"):
        digits = self.head(self.front(x, mode), mode).reshape(-1, 7, 2)
        return 4 * digits[:, :, 0] + digits[:, :, 1]

    def latency_parts(self):
        return {
            "strip_convolution": self.front.latency_rt(),
            "ternary_head": self.head.latency_rt(),
            "decision": 20,
        }


@register("stacked_binary", "2x2 -> 3x3 convolution -> 48 bits -> 16 -> 7")
class StackedBinary(Policy):
    def __init__(self):
        super().__init__()
        self.first = WindowNetwork(2, (2, 2), 16, 4)
        self.second = WindowNetwork(4, (3, 3), 16, 4)
        self.head = BinaryStack((48, 16, 7))

    def score(self, x, mode="exact"):
        features = self.second(self.first(x.reshape(-1, 2, 6, 7), mode), mode)
        return self.head(features.flatten(2).transpose(1, 2).flatten(1), mode)

    def latency_parts(self):
        return {
            "first_convolution": self.first.latency_rt(6, 7),
            "second_convolution": self.second.latency_rt(5, 6),
            "dense": self.head.latency_rt(),
            "decision": 20,
        }


@register("sparse_ternary", "84-wide tower; 8/12 cycles, 0..3/0..7 activations", 7)
class SparseTernary(Policy):
    def __init__(self):
        super().__init__()
        self.head = TernaryHead(
            84, 1, (8, 12), (3, 7), [(12 * c + 37) % 85 for c in range(7)]
        )

    def score(self, x, mode="exact"):
        columns = x.reshape(-1, 2, 6, 7).permute(0, 3, 2, 1).reshape(-1, 84)
        return self.head(columns, mode)

    def latency_parts(self):
        return {"sparse_tower": self.head.latency_rt(), "decision": 20}
